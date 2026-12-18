"""The real-versus-synthetic gap: is it shared across species, can a shared fix close it, and
what can a separate helper do that a fix can't? Three experiments on cached frozen-CLIP
features (written by continual/frozen.py; CPU is enough). See documents/experiment_design.md, section 12.

Experiment 3, gap directions (run first: it predicts experiment 1).
  Each species' gap g_c = mean real training feature - mean DataDream feature. If the gaps
  point the same way for every species, one shared correction (DREAM-style centering) can
  remove most of it; if not, it can't. Reported: the mean cosine between species' gaps, each
  gap's cosine with the mean of the other species' gaps (leave-one-out), the share of each gap
  that the shared direction explains, and two references: how reliably a single species' gap
  is measured (cosine between gaps from two halves of its images) and the cosine expected
  between random directions (about 1/sqrt(512)).

Experiment 1, fix versus isolate. Part 1's linear-probe setting (frozen CLIP, the same
training function, steps and learning rates: scenarios 1, 2, 3), with the synthetic features corrected:
  real_only                 scenario 1
  mix                       scenario 2: real + synthetic in every batch
  mix_center                synthetic features moved by the shared shift (mean real - mean synthetic)
  mix_coral                 synthetic features matched to the real mean and per-dimension spread
  mix_species_shift         each species' synthetic features moved onto its own real mean
  helper                    scenario 3: real-only head + helper on synthetic, weight on validation
  helper_center             the same helper trained on centred synthetic features
Prediction: little difference, because in part 1 every species has real and synthetic images.
Then the same fix where synthetic images stand in for missing real ones (continual replay,
two stages, frozen CLIP as continual/frozen.py): the old species have only synthetic images, so
"synthetic" can mean "old". The shift is measured on the new species (real and synthetic both
there) and applied to the old species' synthetic images:
  cl_synth_oldonly(_center)  only the old species' synthetic images replayed
  cl_synth(_center)          the new species' synthetic images too (removes the shortcut)

Experiment 2, per-species helper weights without validation photos. The synthetic-only
helper has never seen the real training photos, so its accuracy on them is an honest,
per-species estimate of how far to trust it. Shrunk towards its mean (16 photos per species
make it coarse), it sets the helper's weight for each species (the species the main model predicts):
  helper_val_weight        one weight, chosen on validation photos (part 1)
  helper_trust_scaled      that weight scaled per species by the trust score (validation sets the scale)
  helper_trust_free        weight = --trust-scale x trust score (no validation photos at all)
Also: Spearman correlation between the trust score and each species' test gain from the helper.

    python -m pipelines.analysis.gap_experiments                 # results/gap/
    python -m pipelines.analysis.gap_experiments --seeds 1 --linear-steps 50 --helper-steps 50 --splits-n 1  # quick check
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from pipelines import common, tracking
from pipelines.continual.frozen import load_features, new_head, train_head


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/continual"))
    p.add_argument("--out", type=Path, default=Path("results/gap"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--per-class", type=int, default=200, help="As continual/frozen.py (part of the cache key)")
    p.add_argument("--memory-seed", type=int, default=0, help="As continual/frozen.py (part of the cache key)")
    p.add_argument("--seeds", type=int, default=5, help="Part 1 used 5 for the cheap scenarios")
    # Part 1's final settings (results_archive/run2_vm/lr_choice.txt), checkpoint chosen on validation as there.
    p.add_argument("--linear-steps", type=int, default=1600)
    p.add_argument("--linear-lr", type=float, default=3e-2)
    p.add_argument("--helper-steps", type=int, default=1050)
    p.add_argument("--helper-lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--shrink", type=float, default=16, help="Trust score: pseudo-photos of the mean added")
    p.add_argument("--trust-scale", type=float, default=0.5, help="helper_trust_free: weight = this x trust")
    # Continual part, as continual/frozen.py.
    p.add_argument("--splits-n", type=int, default=5)
    p.add_argument("--cl-seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--lr", type=float, default=3e-2)
    p.add_argument("--kd-temperature", type=float, default=2.0)
    return p.parse_args(argv)


def species_means(x, y, n):
    return torch.stack([x[y == c].mean(0) for c in range(n)])


# ---------------------------------------------------------------- experiment 3

def gap_directions(real, synth, n, generator):
    (rx, ry), (sx, sy) = real, synth
    gaps = species_means(rx, ry, n) - species_means(sx, sy, n)
    unit = F.normalize(gaps, dim=-1)
    cos = unit @ unit.T
    off = cos[~torch.eye(n, dtype=torch.bool)]
    loo = torch.stack([F.cosine_similarity(gaps[c], gaps[torch.arange(n) != c].mean(0), dim=0) for c in range(n)])
    shared = gaps.mean(0)
    # Share of each species' gap along the shared direction: (g . s_hat)^2 / |g|^2.
    explained = ((gaps @ F.normalize(shared, dim=0)) ** 2 / (gaps ** 2).sum(-1))

    def half_gap(c, first):
        r, s = rx[ry == c], sx[sy == c]
        pr = torch.randperm(len(r), generator=generator)
        ps = torch.randperm(len(s), generator=generator)
        hr, hs = len(r) // 2, len(s) // 2
        r = r[pr[:hr]] if first else r[pr[hr:]]
        s = s[ps[:hs]] if first else s[ps[hs:]]
        return r.mean(0) - s.mean(0)

    split_half = torch.stack([F.cosine_similarity(half_gap(c, True), half_gap(c, False), dim=0) for c in range(n)])
    rand = F.normalize(torch.randn(2000, gaps.shape[1], generator=generator), dim=-1)
    rand_cos = (rand[:1000] * rand[1000:]).sum(-1).abs().mean()
    real_means = species_means(rx, ry, n)
    per_species = pd.DataFrame({
        "label": range(n), "gap_norm": gaps.norm(dim=-1).tolist(),
        "cos_with_others_mean": loo.tolist(), "share_explained_by_shared": explained.tolist(),
        "split_half_cos": split_half.tolist(),
        "real_mean_norm": real_means.norm(dim=-1).tolist()})
    summary = {
        "pairwise_cos_mean": float(off.mean()), "pairwise_cos_std": float(off.std()),
        "loo_cos_mean": float(loo.mean()), "loo_cos_min": float(loo.min()), "loo_cos_max": float(loo.max()),
        "share_explained_mean": float(explained.mean()),
        "split_half_cos_mean": float(split_half.mean()),
        "random_abs_cos_mean": float(rand_cos),
        "shared_gap_norm": float(shared.norm()), "species_gap_norm_mean": float(gaps.norm(dim=-1).mean())}
    return summary, per_species, cos


# ---------------------------------------------------------------- corrections

def center(sx, shift):
    return F.normalize(sx + shift, dim=-1)


def coral(sx, real_x):
    """Per-dimension mean and spread of the synthetic features matched to the real ones."""
    z = (sx - sx.mean(0)) / (sx.std(0) + 1e-6)
    return F.normalize(z * real_x.std(0) + real_x.mean(0), dim=-1)


def species_shift(sx, sy, real, n):
    rx, ry = real
    shift = species_means(rx, ry, n) - species_means(sx, sy, n)
    return F.normalize(sx + shift[sy], dim=-1)


# ---------------------------------------------------------------- experiments 1 and 2 (part 1 setting)

def part1_runs(data, f, args, n):
    real, val, test = f["train"], f["val"], f["test"]
    synth = f["synthetic"]
    rx, ry = real
    sx, sy = synth
    shift = rx.mean(0) - sx.mean(0)
    corrected = {"": (sx, sy), "_center": (center(sx, shift), sy), "_coral": (coral(sx, rx), sy),
                 "_species_shift": (species_shift(sx, sy, real, n), sy)}
    rows, per_species_rows = [], []
    test_x, test_y = test

    def acc_row(method, seed, pred, extra=None):
        pred = pred.cpu().numpy()
        y = test_y.cpu().numpy()
        rows.append({"method": method, "seed": seed, "accuracy": float((pred == y).mean()),
                     "macro_f1": float(f1_score(y, pred, average="macro")), **(extra or {})})

    def per_class(pred):
        pred, y = pred.cpu().numpy(), test_y.cpu().numpy()
        return np.array([(pred[y == c] == c).mean() for c in range(n)])

    for seed in range(args.seeds):
        print(f"== part 1 setting, seed {seed}")
        common.seed_everything(seed)
        main = new_head(data, args.device)
        common.train_on_features(main, [(real, args.batch)], val, args.linear_steps, args.linear_lr, args, "real_only")
        with torch.no_grad():
            main_logits = main(test_x)
        acc_row("real_only", seed, main_logits.argmax(-1))
        for suffix in ["", "_center", "_coral", "_species_shift"]:
            common.seed_everything(seed)
            head = new_head(data, args.device)
            common.train_on_features(head, [(real, args.batch), (corrected[suffix], args.batch)], val,
                                     args.linear_steps, args.linear_lr, args, "mix" + suffix)
            with torch.no_grad():
                acc_row("mix" + suffix, seed, head(test_x).argmax(-1))

        for suffix in ["", "_center"]:
            common.seed_everything(seed)
            helper = common.make_helper(rx.shape[1], n).to(args.device)
            common.train_on_features(helper, [(corrected[suffix], args.batch)], val,
                                     args.helper_steps, args.helper_lr, args, "helper" + suffix)
            w, _ = common.choose_weight(main, helper, val)
            with torch.no_grad():
                p_main, p_help = main(test_x).softmax(-1), helper(test_x).softmax(-1)
                pred = common.combine(p_main, p_help, w).argmax(-1)
            acc_row("helper" + suffix, seed, pred, {"helper_weight": w})
            if suffix:
                continue

            # Experiment 2: trust each species by the helper's accuracy on the real training photos.
            with torch.no_grad():
                train_pred = helper(rx).argmax(-1)
            hits = torch.stack([(train_pred[ry == c] == c).float().sum() for c in range(n)])
            counts = torch.stack([(ry == c).float().sum() for c in range(n)])
            raw = hits / counts
            trust = (hits + args.shrink * raw.mean()) / (counts + args.shrink * 1.0)
            with torch.no_grad():
                main_pick = p_main.argmax(-1)
                scaled = (w * trust / trust.mean()).clamp(0, 1)[main_pick][:, None]
                acc_row("helper_trust_scaled", seed, common.combine(p_main, p_help, scaled).argmax(-1))
                free = (args.trust_scale * trust).clamp(0, 1)[main_pick][:, None]
                acc_row("helper_trust_free", seed, common.combine(p_main, p_help, free).argmax(-1))
                helper_alone = p_help.argmax(-1)
            gain = per_class(pred) - per_class(main_logits.argmax(-1))
            rho, pval = spearmanr(trust.cpu().numpy(), gain)
            rho_alone, _ = spearmanr(trust.cpu().numpy(), per_class(helper_alone))
            rows[-1].update({"trust_gain_spearman": float(rho), "trust_gain_p": float(pval)})
            for c in range(n):
                per_species_rows.append({"seed": seed, "label": c, "trust": float(trust[c]),
                                         "trust_raw": float(raw[c]), "helper_gain": float(gain[c]),
                                         "helper_alone_test_accuracy": float(per_class(helper_alone)[c]),
                                         "trust_vs_helper_alone_spearman": float(rho_alone)})
    return rows, per_species_rows


# ---------------------------------------------------------------- experiment 1, continual half

def continual_runs(data, f, args, n):
    """Two stages, frozen CLIP, as continual/frozen.py's head_synth(_oldonly), with and without the shift."""
    device, b = args.device, args.batch
    test_x, test_y = f["test"]
    rows = []
    for split in range(args.splits_n):
        order = np.random.default_rng(10_000 + split).permutation(n)
        groups = [sorted(g.tolist()) for g in np.array_split(order, 2)]
        stage_of = torch.empty(n, dtype=torch.long, device=device)
        for t, g in enumerate(groups):
            stage_of[torch.tensor(g, device=device)] = t
        seen = [stage_of <= t for t in range(2)]

        def part(name, mask):
            x, y = f[name]
            keep = mask[y]
            return x[keep], y[keep]

        old_mask, new_mask = stage_of == 0, stage_of == 1
        nr, ns = part("train", new_mask), part("synthetic", new_mask)
        shift = nr[0].mean(0) - ns[0].mean(0)  # measured on the new species only: their photos are there
        old_s = part("synthetic", old_mask)
        variants = {"": (old_s, ns), "_center": ((center(old_s[0], shift), old_s[1]), (center(ns[0], shift), ns[1]))}
        for seed in range(args.cl_seeds):
            for name in ["cl_synth_oldonly", "cl_synth"]:
                for suffix, (old_syn, new_syn) in variants.items():
                    torch.manual_seed(1_000 * split + seed)
                    head = train_head(new_head(data, device), [(*part("train", old_mask), b, 1.0)], seen[0], args)
                    torch.manual_seed(1_000 * split + seed)
                    sources = [(*nr, b, 0.5), (*old_syn, b, 0.5)]
                    if name == "cl_synth":
                        sources = [(*nr, b, 0.25), (*new_syn, b, 0.25), (*old_syn, b, 0.5)]
                    train_head(head, sources, seen[1], args)
                    with torch.no_grad():
                        pred = head(test_x).argmax(-1)
                    is_old = old_mask[test_y]
                    rows.append({"method": name + suffix, "split": split, "seed": seed,
                                 "accuracy": float((pred == test_y).float().mean()),
                                 "accuracy_old": float((pred[is_old] == test_y[is_old]).float().mean()),
                                 "accuracy_new": float((pred[~is_old] == test_y[~is_old]).float().mean()),
                                 # old species' photos predicted as some old species (the shortcut
                                 # "real photo = new species" pushes this down)
                                 "old_predicted_as_old": float(old_mask[pred[is_old]].float().mean())})
    return rows


def main(argv=None):
    args = parse_args(argv)
    data, cache = load_features(args)
    n = len(data["classes"])
    f = {name: (x.to(args.device), y.to(args.device)) for name, (x, y) in data["features"].items()}
    args.out.mkdir(parents=True, exist_ok=True)

    gen = torch.Generator().manual_seed(0)
    summary3, species3, cos = gap_directions(
        tuple(t.cpu() for t in f["train"]), tuple(t.cpu() for t in f["synthetic"]), n, gen)
    species3["species"] = data["classes"]
    species3.to_csv(args.out / "gap_directions_per_species.csv", index=False)
    pd.DataFrame(cos.numpy(), index=data["classes"], columns=data["classes"]).to_csv(args.out / "gap_cosine_matrix.csv")
    (args.out / "gap_directions.json").write_text(json.dumps(summary3, indent=2) + "\n")
    print("Experiment 3, gap directions:")
    for k, v in summary3.items():
        print(f"  {k}: {v:.3f}")

    rows, per_species = part1_runs(data, f, args, n)
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "part1_runs.csv", index=False)
    pd.DataFrame(per_species).to_csv(args.out / "trust_per_species.csv", index=False)
    cl = pd.DataFrame(continual_runs(data, f, args, n))
    cl.to_csv(args.out / "continual_runs.csv", index=False)

    args.seed = list(range(args.seeds))
    info = {**tracking.provenance(args, args.synthetic_dir), "features_cache": str(cache)}
    (args.out / "run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    s1 = runs.groupby("method", sort=False)[["accuracy", "macro_f1"]].agg(["mean", "std"]) * 100
    s1.columns = [f"{m}_{s}" for m, s in s1.columns]
    if "helper_weight" in runs:
        s1["helper_weight"] = runs.groupby("method", sort=False)["helper_weight"].mean()
    s1.to_csv(args.out / "part1_summary.csv")
    s2 = cl.groupby("method", sort=False)[["accuracy", "accuracy_old", "accuracy_new",
                                          "old_predicted_as_old"]].agg(["mean", "std"]) * 100
    s2.columns = [f"{m}_{s}" for m, s in s2.columns]
    s2.to_csv(args.out / "continual_summary.csv")
    print("Experiments 1 and 2, part 1 setting (accuracy %):")
    print(s1.round(1).to_string())
    rho = runs["trust_gain_spearman"].dropna()
    print(f"Trust score vs per-species helper gain: Spearman {rho.mean():.2f} (seeds: {', '.join(f'{r:.2f}' for r in rho)})")
    print("Experiment 1, continual replay (accuracy %):")
    print(s2.round(1).to_string())
    print(f"Wrote {args.out}/")


if __name__ == "__main__":
    main()
