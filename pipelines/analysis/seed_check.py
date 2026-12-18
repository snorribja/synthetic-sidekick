"""Do the conclusions about DataDream's images come from its shared seed?

DataDream seeds every class with the same seed, so image i of every species starts from the
same noise (background_test.py found two species' images with one seed as alike as two images
of one species). `SEED_PER_CLASS=1 bash scripts/datadream.sh generate` makes a set with a different
seed per species and nothing else changed (same LoRA, prompt, guidance, steps). This compares
images 0..n-1 of each species from both sets (`old`: data/synthetic, `new`: the per-species
seeds), on frozen CLIP ViT-B/16 features, with the final runs' probe settings:

  seed structure    mean cosine similarity of two images: other species, same seed position;
                    same species; other species, other position
  diversity         mean pairwise cosine distance within a species (real training photos: ~0.15)
  fidelity_ratio    distance to the species' real training centroid / that of new real photos
  species pairs     cosine between species centroids after removing the set's mean feature (as
                    documents/scripts/make_similarity_figures.py); Spearman with held-out real photos'
                    pair similarities, and the Mycena galopus - M. leptocephala pair
  d_A               proxy A-distance from the real train + val photos
  probes            per seed: real_only (scenario 1), alone (S), mix (2), helper (3), on the real
                    test photos; accuracy, macro F1, and alone's accuracy on the two Mycena
  tests             new - old per probe, paired by seed

With --views, background_test.py also runs on each set (mushroom size and count, and the gap and
probes on mushroom-only and background-only views): results/seed_check/views_<set>/.

GPU: features of ~7,000 images (cached), a few minutes; probes on --train-device.

    python -m pipelines.analysis.seed_check --new-dir data/synthetic_seedperclass --views    # results/seed_check/
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import f1_score

from pipelines import common, tracking
from pipelines.analysis import background_test
from pipelines.analysis.domain_gap import proxy_a_distance
from pipelines.analysis.synthetic_quality import mean_pairwise

PAIR = ("Mycena galopus", "Mycena leptocephala")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--old-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--new-dir", type=Path, default=Path("data/synthetic_seedperclass"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"), help="For --views")
    p.add_argument("--per-class", type=int, default=50, help="Images 0..n-1 of each species from each set")
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"), help="Run files of the final runs")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/seed_check"))
    p.add_argument("--out", type=Path, default=Path("results/seed_check"))
    p.add_argument("--views", action="store_true", help="Also run background_test.py on each set")
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--train-device", default="cpu", help="Where the probes train")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--folds", type=int, default=5)
    return p.parse_args(argv)


def link_subset(src, dest, classes, n):
    """dest/<species>/<i>.png -> src/<species>/<i>.png for i < n, so every script reads the same images."""
    for species in classes:
        files = {int(m.group(1)): f for f in (src / species).glob("*.png") if (m := re.fullmatch(r"(\d+)\.png", f.name))}
        missing = [i for i in range(n) if i not in files]
        if missing:
            raise SystemExit(f"{src / species} lacks images {missing[:5]}{'...' if len(missing) > 5 else ''}")
        (dest / species).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            link = dest / species / f"{i}.png"
            if not link.is_symlink():
                link.symlink_to(files[i].resolve())
    return dest


def features(args, sets, classes):
    """{name: (x, y, index)} of frozen, normalised CLIP features; index = file number (seed position)."""
    key = hashlib.md5(json.dumps({"splits": tracking.splits_md5(args.splits), "n": args.per_class,
                                  "old": tracking.synthetic_md5(args.old_dir),
                                  "new": tracking.synthetic_md5(args.new_dir)}).encode()).hexdigest()[:12]
    path = args.cache_dir / f"features_{key}.pt"
    if path.exists():
        print(f"Using cached features {path}")
        return torch.load(path, map_location="cpu", weights_only=False)
    model, preprocess = common.load_clip(args.device)
    clf = common.Classifier(model.visual, torch.nn.Identity())
    datasets = {name: common.SplitDataset(args.splits / f"{name}.csv", preprocess) for name in ("train", "val", "test")}
    datasets.update({name: common.synthetic_dataset(folder, classes, preprocess) for name, folder in sets.items()})
    out = {}
    with torch.no_grad():
        for name, ds in datasets.items():
            x, y = common.extract_features(clf, ds, args)
            index = torch.tensor([int(Path(p).stem) for p, _ in ds.samples]) if hasattr(ds, "samples") \
                else torch.full((len(y),), -1)
            out[name] = (x.float().cpu(), y.cpu(), index)
            print(f"  features of {name}: {len(y)} images", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def centroid_sims(x, y, k):
    x = x - x.mean(0)
    c = F.normalize(torch.stack([x[y == c].mean(0) for c in range(k)]), dim=1)
    return (c @ c.T).numpy()


def image_measures(f, name, classes):
    """Seed structure, diversity, fidelity, species pairs and d_A of one synthetic set."""
    x, y, idx = f[name]
    k = len(classes)
    sim = x @ x.T
    same_species = y[:, None] == y[None, :]
    same_index = idx[:, None] == idx[None, :]
    off = ~torch.eye(len(x), dtype=torch.bool)
    tx, ty, _ = f["train"]
    vx, vy, _ = f["val"]
    div, fid = [], []
    for c in range(k):
        centre = F.normalize(tx[ty == c].mean(0), dim=0)
        fid.append((1 - x[y == c] @ centre).mean().item() / (1 - vx[vy == c] @ centre).mean().item())
        div.append(mean_pairwise(x[y == c]))
    held_x = torch.cat([f["val"][0], f["test"][0]])
    held_y = torch.cat([f["val"][1], f["test"][1]])
    iu = np.triu_indices(k, 1)
    pair_set, pair_real = centroid_sims(x, y, k)[iu], centroid_sims(held_x, held_y, k)[iu]
    a, b = classes.index(PAIR[0]), classes.index(PAIR[1])
    real_x = torch.cat([tx, vx]).numpy()
    error, d_a = proxy_a_distance(real_x, x.numpy(), 5, 0)
    return {"set": name,
            "sim_other_species_same_seed": sim[~same_species & same_index].mean().item(),
            "sim_same_species": sim[same_species & off].mean().item(),
            "sim_other_species_other_seed": sim[~same_species & ~same_index].mean().item(),
            "diversity": float(np.mean(div)), "fidelity_ratio": float(np.mean(fid)),
            "pair_sim_mean": float(pair_set.mean()),
            "pair_spearman_vs_real": spearmanr(pair_set, pair_real).statistic,
            "mycena_pair_sim": centroid_sims(x, y, k)[a, b],
            "mycena_pair_sim_real": centroid_sims(held_x, held_y, k)[a, b],
            "d_A": d_a, "d_A_error": error}


def probes(args, f, classes, set_names):
    dev = args.train_device
    ref = json.loads((args.results / "linear_real__helper_synth_seed0.json").read_text())
    s = argparse.Namespace(**ref["settings"])
    s.device = dev
    model, _ = common.load_clip("cpu")
    zeroshot = common.zeroshot_head(model, classes, common.load_prompt(args.splits), "cpu").to(dev)
    del model
    g = {k: (x.to(dev), y.to(dev)) for k, (x, y, _) in f.items()}
    test_x, test_y = g["test"]
    y_np = test_y.cpu().numpy()
    pair = [classes.index(p) for p in PAIR]
    n, rows = len(classes), []

    def head():
        h = torch.nn.Linear(zeroshot.in_features, n).to(dev)
        h.load_state_dict(zeroshot.state_dict())
        return h

    def record(method, synth, seed, pred, extra=None):
        p = pred.cpu().numpy()
        rows.append({"method": method, "set": synth, "seed": seed, "accuracy": float((p == y_np).mean()) * 100,
                     "macro_f1": float(f1_score(y_np, p, average="macro")) * 100,
                     **{f"acc_{classes[c]}": float((p[y_np == c] == c).mean()) * 100 for c in pair}, **(extra or {})})
        print(f"  seed {seed} {method} {synth}: {rows[-1]['accuracy']:.2f}", flush=True)

    for seed in range(args.seeds):
        common.seed_everything(seed)
        main = head()
        common.train_on_features(main, [(g["train"], s.real_batch)], g["val"], s.linear_steps, s.linear_lr, s, "real")
        with torch.no_grad():
            main_probs = main(test_x).softmax(-1)
        record("real_only", "-", seed, main_probs.argmax(-1))
        for name in set_names:
            common.seed_everything(seed)
            alone = head()
            common.train_on_features(alone, [(g[name], s.synthetic_batch)], g["val"], s.linear_steps, s.linear_lr,
                                     s, f"alone_{name}")
            with torch.no_grad():
                record("alone", name, seed, alone(test_x).argmax(-1))
            common.seed_everything(seed)
            mix = head()
            common.train_on_features(mix, [(g["train"], s.real_batch), (g[name], s.synthetic_batch)], g["val"],
                                     s.linear_steps, s.linear_lr, s, f"mix_{name}")
            with torch.no_grad():
                record("mix", name, seed, mix(test_x).argmax(-1))
            common.seed_everything(seed)
            helper = common.make_helper(zeroshot.in_features, n).to(dev)
            common.train_on_features(helper, [(g[name], s.synthetic_batch)], g["val"], s.helper_steps, s.helper_lr,
                                     s, f"helper_{name}")
            w, _ = common.choose_weight(main, helper, g["val"])
            with torch.no_grad():
                p = common.combine(main_probs, helper(test_x).softmax(-1), w)
            record("helper", name, seed, p.argmax(-1), {"helper_weight": w})
    return pd.DataFrame(rows)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    classes = common.load_classes(args.splits)
    sets = {"old": link_subset(args.old_dir, args.cache_dir / f"sets/old{args.per_class}", classes, args.per_class),
            "new": link_subset(args.new_dir, args.cache_dir / f"sets/new{args.per_class}", classes, args.per_class)}
    f = features(args, sets, classes)

    measures = pd.DataFrame([image_measures(f, name, classes) for name in sets])
    measures.to_csv(args.out / "seed_check_images.csv", index=False)
    print(measures.round(3).T.to_string())

    runs = probes(args, f, classes, list(sets))
    runs.to_csv(args.out / "seed_check_runs.csv", index=False)
    cols = ["accuracy", "macro_f1", *[f"acc_{p}" for p in PAIR], "helper_weight"]
    summary = runs.groupby(["method", "set"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(args.out / "seed_check_summary.csv")
    tests = []
    for method in ("alone", "mix", "helper"):
        old = runs[(runs.method == method) & (runs.set == "old")].set_index("seed")
        new = runs[(runs.method == method) & (runs.set == "new")].set_index("seed")
        for metric in ("accuracy", "macro_f1"):
            d = new[metric] - old[metric]
            tests.append({"comparison": f"{method}: new - old", "metric": metric, "mean": d.mean(), "std": d.std(),
                          "seeds_better": int((d > 0).sum()), "n": len(d),
                          "p_paired_t": ttest_rel(new[metric], old[metric]).pvalue if len(d) > 1 else np.nan})
    tests = pd.DataFrame(tests)
    tests.to_csv(args.out / "seed_check_tests.csv", index=False)
    print(summary.round(2).to_string())
    print(tests.round(3).to_string(index=False))

    args.seed = list(range(args.seeds))
    info = tracking.provenance(args, args.new_dir)
    info["old_synthetic_dir"], info["old_synthetic_md5"] = str(args.old_dir), tracking.synthetic_md5(args.old_dir)
    (args.out / "seed_check_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    if args.views:
        for name, folder in sets.items():
            print(f"== background_test on {name}", flush=True)
            background_test.main([
                "--splits", str(args.splits), "--synthetic-dir", str(folder), "--augmented-dir", str(args.augmented_dir),
                "--results", str(args.results), "--cache-dir", str(args.cache_dir / "views"),
                "--out", str(args.out / f"views_{name}"), "--device", args.device, "--train-device", args.train_device,
                "--num-workers", str(args.num_workers), "--eval-batch-size", str(args.eval_batch_size),
                "--seeds", str(args.seeds)])


if __name__ == "__main__":
    main()
