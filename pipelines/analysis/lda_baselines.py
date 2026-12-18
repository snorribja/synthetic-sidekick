"""LDA on part 1's few-shot split: does the classifier that won the continual test (species means + one
shared covariance, 54.4% there) also beat the linear probe here, and can synthetic images help it?

Frozen CLIP ViT-B/16 features (synthetic_quality.py's cache; CPU is enough). Same 16 real photos per
species, validation and test as part 1.

  lda_real            means and shared covariance from the real photos; shrinkage chosen on validation
  lda_real_a0.5       the same with shrinkage 0.5, as in the continual test (nothing tuned)
  lda_cov_synth       real means; covariance = average of the real and the DataDream within-species
                      covariances (synthetic images used only for the spread, never for the means)
  lda_cov_aug         the same with augmented copies of the real photos (control)
  lda_means_mix       means from real and DataDream images (equal weight), covariance from real: what the
                      real-synthetic gap does to the means (expected to hurt)
  lda+helper_synth    lda_real's probabilities combined with a helper trained on DataDream images, as
                      scenario 3 (helper weight chosen on validation accuracy)
  lda+helper_aug      the same helper on augmented images (control, as 3C)

LDA probabilities: softmax(-Mahalanobis / 2 / T), T fitted on validation NLL. References from the run
files: scenario 1 (linear probe) and 3 (probe + synthetic helper), same seeds, paired.
Shrinkage is chosen on validation from 0.05 to 0.95; the covariance variants reuse the shrinkage
chosen for lda_real so only the spread changes.

    python -m pipelines.analysis.lda_baselines                       # results/lda/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score

from pipelines import common, tracking
from pipelines.analysis.calibration_controls import fit_temperature, metrics
from pipelines.analysis.synthetic_quality import frozen_features

SHRINKAGES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"), help="Run files of the final runs")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/quality"))
    p.add_argument("--features", type=Path, default=None,
                   help="A synthetic_quality.py cache file to use as is (e.g. copied from the VM or Modal)")
    p.add_argument("--out", type=Path, default=Path("results/lda"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5, help="Helper seeds (LDA itself has no randomness)")
    return p.parse_args(argv)


def within(x, y, n):
    means = torch.stack([x[y == c].mean(0) for c in range(n)])
    centred = x - means[y]
    return means, centred.T @ centred / (len(x) - n)


def shrink(cov, a):
    d = cov.shape[0]
    return (1 - a) * cov + a * cov.trace() / d * torch.eye(d, dtype=cov.dtype)


def lda_scores(x, means, cov):
    """-Mahalanobis distance / 2 to each species mean (the LDA log-likelihood up to a constant)."""
    precision = torch.linalg.inv(cov)
    out = []
    for chunk in x.split(1024):
        diff = chunk[:, None, :] - means[None]
        out.append(-0.5 * torch.einsum("psd,de,pse->ps", diff, precision, diff))
    return torch.cat(out)


def accuracy(pred, y):
    return float((pred == y).float().mean())


def run_reference(results, name, seed):
    path = results / f"{name}_seed{seed}.json"
    return json.loads(path.read_text()) if path.exists() else None


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.features, weights_only=False) if args.features else frozen_features(args)
    f = {k: (x.double(), y) for k, (x, y) in data["features"].items()}
    n = len(data["classes"])
    (rx, ry), (vx, vy), (tx, ty) = f["train"], f["val"], f["test"]
    rows = []

    def add(method, scores_val, scores_test, seed=None, extra=None):
        t = fit_temperature(scores_val.softmax(-1).float(), vy)
        p_test = (scores_test / t).softmax(-1).float()
        pred = p_test.argmax(-1)
        rows.append({"method": method, "seed": seed, "accuracy": accuracy(pred, ty) * 100,
                     "macro_f1": f1_score(ty.numpy(), pred.numpy(), average="macro") * 100,
                     "val_accuracy": accuracy(scores_val.argmax(-1), vy) * 100,
                     **{k: v for k, v in metrics(p_test, ty).items() if k in ("ece", "nll")},
                     "temperature": t, **(extra or {})})
        return (scores_val / t).softmax(-1).float(), p_test

    means, cov = within(rx, ry, n)
    val_acc = {a: accuracy(lda_scores(vx, means, shrink(cov, a)).argmax(-1), vy) for a in SHRINKAGES}
    a_best = max(SHRINKAGES, key=lambda a: (val_acc[a], -abs(a - 0.5)))
    print("Validation accuracy by shrinkage:", {a: round(v * 100, 1) for a, v in val_acc.items()}, "->", a_best)

    covs = {"lda_real": (means, shrink(cov, a_best)), "lda_real_a0.5": (means, shrink(cov, 0.5))}
    for name, key in (("lda_cov_synth", "synthetic"), ("lda_cov_aug", "augmented")):
        _, cov_other = within(*f[key], n)
        covs[name] = (means, shrink(0.5 * cov + 0.5 * cov_other, a_best))
    synth_means, _ = within(*f["synthetic"], n)
    covs["lda_means_mix"] = (0.5 * means + 0.5 * synth_means, shrink(cov, a_best))
    probs = {}
    for name, (m, c) in covs.items():
        probs[name] = add(name, lda_scores(vx, m, c), lda_scores(tx, m, c),
                          extra={"shrinkage": a_best if name != "lda_real_a0.5" else 0.5})

    # LDA + helper, per seed, helper trained exactly as scenario 3's (settings from its run file)
    ref = run_reference(args.results, "linear_real__helper_synth", 0)
    s = argparse.Namespace(**(ref["settings"] if ref else {}))
    s.device = "cpu"
    for key in ("helper_steps", "helper_lr", "synthetic_batch", "weight_decay", "eval_every"):
        if not hasattr(s, key):
            setattr(s, key, {"helper_steps": 1050, "helper_lr": 1e-2, "synthetic_batch": 32,
                             "weight_decay": 1e-4, "eval_every": 50}[key])
    pv, pt = probs["lda_real"]
    val_f = (vx.float(), vy)
    for seed in range(args.seeds):
        for name, key in (("synth", "synthetic"), ("aug", "augmented")):
            common.seed_everything(seed)
            helper = common.make_helper(rx.shape[1], n)
            common.train_on_features(helper, [((f[key][0].float(), f[key][1]), s.synthetic_batch)], val_f,
                                     s.helper_steps, s.helper_lr, s, f"helper_{name}")
            with torch.no_grad():
                hv, ht = helper(vx.float()).softmax(-1), helper(tx.float()).softmax(-1)
            best_w, best = 0.0, -1.0
            for w in torch.linspace(0, 1, 21).tolist():
                acc = accuracy(common.combine(pv, hv, w).argmax(-1), vy)
                if acc > best:
                    best_w, best = w, acc
            p = common.combine(pt, ht, best_w)
            pred = p.argmax(-1)
            rows.append({"method": f"lda+helper_{name}", "seed": seed, "accuracy": accuracy(pred, ty) * 100,
                         "macro_f1": f1_score(ty.numpy(), pred.numpy(), average="macro") * 100,
                         "val_accuracy": best * 100, **{k: v for k, v in metrics(p, ty).items() if k in ("ece", "nll")},
                         "helper_weight": best_w})
            print(f"  seed {seed} lda+helper_{name}: {rows[-1]['accuracy']:.2f} (w {best_w:.2f})")

    # references from the run files, same seeds
    for label, name in (("1 linear probe", "linear_real"), ("3 probe + synthetic helper", "linear_real__helper_synth"),
                        ("3C probe + augmented helper", "linear_real__helper_aug")):
        for seed in range(args.seeds):
            r = run_reference(args.results, name, seed)
            if r:
                rows.append({"method": f"run {label}", "seed": seed, "accuracy": r["test_accuracy"] * 100,
                             "macro_f1": r["test_macro_f1"] * 100, "ece": r.get("test_ece", np.nan) * 100,
                             "nll": r.get("test_nll", np.nan)})

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "lda_runs.csv", index=False)
    summary = runs.groupby("method", sort=False)[["accuracy", "macro_f1", "ece", "nll"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(args.out / "lda_summary.csv")
    tests = []
    probe = runs[runs.method == "run 1 linear probe"].set_index("seed")["accuracy"]
    for method, g in runs.groupby("method", sort=False):
        if method.startswith("run "):
            continue
        acc = g.set_index("seed")["accuracy"] if g.seed.notna().all() else None
        if acc is None:  # deterministic: the same value against every seed of the probe
            d = g.accuracy.iloc[0] - probe
        else:
            d = acc - probe.loc[acc.index]
        tests.append({"method": method, "minus_linear_probe": d.mean(), "std": d.std(),
                      "seeds_better": int((d > 0).sum()), "n": len(d),
                      "p_paired_t": ttest_rel(acc, probe.loc[acc.index]).pvalue if acc is not None else np.nan})
    pd.DataFrame(tests).to_csv(args.out / "lda_vs_probe.csv", index=False)
    args.seed = list(range(args.seeds))
    info = {**tracking.provenance(args, args.synthetic_dir), "shrinkage_chosen": a_best,
            "val_accuracy_by_shrinkage": val_acc}
    (args.out / "lda_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    pd.set_option("display.width", 200)
    print(summary.round(2).to_string())
    print(pd.DataFrame(tests).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
