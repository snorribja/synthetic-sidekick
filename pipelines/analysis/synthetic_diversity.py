"""Is lack of diversity why augmentation beats the DataDream images? The causal check.

synthetic_quality.py found the DataDream images as close to each species as new real photos
(fidelity ratio 1.01) and not copies of the training photos, but half as varied (mean pairwise
distance 0.08 against 0.15 for real photos; the augmented real copies 0.19). If diversity is what they
lack, augmenting the synthetic images with the same recipe as the real ones (shorter side 256,
TrivialAugmentWide, one copy per image, so still 200 per species) should close part of the gap to the
augmented real images, in mixing and in a helper. Image pools, 200 per species each:

  synthetic        the DataDream images (scenarios 2 and 3)
  synthetic_aug    each DataDream image augmented once
  synthetic_half   half of them augmented (every other image): a dose in between
  augmented        augmented real photos (2A and 3C, the target)

Per pool: diversity (mean pairwise cosine distance per species) and fidelity (distance to the real
training centroid relative to new real photos'), then, per seed, part 1's linear probe trained on
real + pool (mix_<pool>, as scenario 2) and a helper on the pool (helper_<pool>, as 3), with the run
files' settings; real_only as scenario 1. Paired by seed against mix_synthetic / helper_synthetic.

Features of the augmented DataDream images need the GPU once (~6,000 images, cached beside the
frozen features); the rest runs on the CPU.

    python -m pipelines.analysis.synthetic_diversity                     # results/diversity/
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score

from pipelines import common, tracking
from pipelines.continual.frozen import AugmentedPhotos
from pipelines.analysis.synthetic_quality import frozen_features, mean_pairwise


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"), help="Run files of the final runs")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/quality"))
    p.add_argument("--features", type=Path, default=None, help="A synthetic_quality.py cache file to use as is")
    p.add_argument("--out", type=Path, default=Path("results/diversity"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--train-device", default="cpu", help="Where the probes and helpers train")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--aug-seed", type=int, default=0)
    return p.parse_args(argv)


def augmented_synthetic(args, data):
    """Frozen-CLIP features of each DataDream image augmented once (cached)."""
    paths = data["paths"]["synthetic"]
    labels = data["features"]["synthetic"][1].tolist()
    key = hashlib.md5(json.dumps([paths, args.aug_seed]).encode()).hexdigest()[:12]
    path = args.cache_dir / f"synthetic_aug_{key}.pt"
    if path.exists():
        print(f"Using cached features {path}")
        return torch.load(path, weights_only=False)
    model, preprocess = common.load_clip(args.device)
    classes = data["classes"]
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), args.device)
    clf = common.Classifier(model.visual, head)
    dataset = AugmentedPhotos(paths, labels, 1, preprocess, args.aug_seed)
    x, y = common.extract_features(clf, dataset, args)
    out = (x.float().cpu(), y.cpu())
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    return out


def pool_measures(pool, train, val, n):
    (px, py), (tx, ty), (vx, vy) = pool, train, val
    rows = []
    for c in range(n):
        centre = tx[ty == c].mean(0)
        centre = centre / centre.norm()
        val_dist = (1 - vx[vy == c] @ centre).mean().item()
        rows.append({"label": c, "pairwise_dist": mean_pairwise(px[py == c]),
                     "fidelity_ratio": (1 - px[py == c] @ centre).mean().item() / val_dist})
    return pd.DataFrame(rows)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.features, weights_only=False) if args.features else frozen_features(args)
    n = len(data["classes"])
    feats = dict(data["features"])
    feats["synthetic_aug"] = augmented_synthetic(args, data)
    sx, sy = feats["synthetic"]
    ax_, _ = feats["synthetic_aug"]
    half = torch.arange(len(sx)) % 2 == 1
    feats["synthetic_half"] = (torch.where(half[:, None], ax_, sx), sy)
    pools = ["synthetic", "synthetic_half", "synthetic_aug", "augmented"]

    measures = []
    for name in pools + ["train"]:
        m = pool_measures(feats[name], feats["train"], feats["val"], n).assign(pool=name)
        measures.append(m)
    measures = pd.concat(measures)
    measures.to_csv(args.out / "diversity_per_species.csv", index=False)
    overview = measures.groupby("pool", sort=False)[["pairwise_dist", "fidelity_ratio"]].mean()
    print(overview.round(3).to_string())

    dev = args.train_device
    f = {k: (x.to(dev), y.to(dev)) for k, (x, y) in feats.items()}
    ref = json.loads((args.results / "linear_real__helper_synth_seed0.json").read_text())
    s = argparse.Namespace(**ref["settings"])
    s.device = dev
    model, _ = common.load_clip("cpu")
    zeroshot = common.zeroshot_head(model, data["classes"], common.load_prompt(args.splits), "cpu").to(dev)
    del model
    test_x, test_y = f["test"]
    rows = []

    def record(method, seed, pred, extra=None):
        p, y = pred.cpu().numpy(), test_y.cpu().numpy()
        rows.append({"method": method, "seed": seed, "accuracy": float((p == y).mean()) * 100,
                     "macro_f1": float(f1_score(y, p, average="macro")) * 100, **(extra or {})})
        print(f"  seed {seed} {method}: {rows[-1]['accuracy']:.2f}")

    def new_head():
        head = torch.nn.Linear(zeroshot.in_features, n).to(dev)
        head.load_state_dict(zeroshot.state_dict())
        return head

    for seed in range(args.seeds):
        common.seed_everything(seed)
        main = new_head()
        common.train_on_features(main, [(f["train"], s.real_batch)], f["val"], s.linear_steps, s.linear_lr, s, "real")
        with torch.no_grad():
            record("real_only", seed, main(test_x).argmax(-1))
        for pool in pools:
            common.seed_everything(seed)
            head = new_head()
            common.train_on_features(head, [(f["train"], s.real_batch), (f[pool], s.synthetic_batch)], f["val"],
                                     s.linear_steps, s.linear_lr, s, f"mix_{pool}")
            with torch.no_grad():
                record(f"mix_{pool}", seed, head(test_x).argmax(-1))
            common.seed_everything(seed)
            helper = common.make_helper(zeroshot.in_features, n).to(dev)
            common.train_on_features(helper, [(f[pool], s.synthetic_batch)], f["val"], s.helper_steps, s.helper_lr,
                                     s, f"helper_{pool}")
            w, _ = common.choose_weight(main, helper, f["val"])
            with torch.no_grad():
                p = common.combine(main(test_x).softmax(-1), helper(test_x).softmax(-1), w)
                alone = helper(test_x).argmax(-1)
            record(f"helper_{pool}", seed, p.argmax(-1), {"helper_weight": w})
            record(f"alone_{pool}", seed, alone)

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "diversity_runs.csv", index=False)
    summary = runs.groupby("method", sort=False)[["accuracy", "macro_f1", "helper_weight"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(args.out / "diversity_summary.csv")
    tests = []
    for kind in ("mix", "helper", "alone"):
        base = runs[runs.method == f"{kind}_synthetic"].set_index("seed")["accuracy"]
        for pool in pools[1:]:
            other = runs[runs.method == f"{kind}_{pool}"].set_index("seed")["accuracy"]
            d = other - base
            tests.append({"comparison": f"{kind}: {pool} - synthetic", "mean": d.mean(), "std": d.std(),
                          "seeds_better": int((d > 0).sum()), "n": len(d),
                          "p_paired_t": ttest_rel(other, base).pvalue if len(d) > 1 else np.nan})
    tests = pd.DataFrame(tests)
    tests.to_csv(args.out / "diversity_tests.csv", index=False)
    overview.to_csv(args.out / "diversity_overview.csv")
    args.seed = list(range(args.seeds))
    (args.out / "diversity_info.json").write_text(
        json.dumps(tracking.provenance(args, args.synthetic_dir), indent=2, default=str) + "\n")
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())
    print(tests.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
