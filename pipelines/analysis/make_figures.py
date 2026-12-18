"""Paper figures from the result files (CPU). Each figure is drawn only if its inputs exist, so this can
run at any point; missing inputs are listed at the end. PNG (300 dpi) and PDF in --out.

  scenarios        test accuracy of every scenario, by main model, mean ± std over seeds
  paired           seed-by-seed differences for the key comparisons (synthetic added, mixing vs
                   helper, augmentation vs synthetic, synthetic on top of augmentation)
  cost_accuracy    accuracy against training compute (PFLOPs), one-off synthetic cost noted
  sweeps           loss weight and number of synthetic images per species
  calibration      ECE of the main model, temperature scaling, uniform blending and the helpers
  quality          fidelity, diversity and copying of DataDream, augmented and real images
                   (+ the diversity check's pools, if synthetic_diversity.py has run)
  continual        accuracy against storage kept: frozen CLIP (step 1, routers) and fine-tuned (step 2)
  drift            drift correction by probe (head and LDA) and how good each drift estimate is
  gap              how shared the real-synthetic gap is, and how stable across encoders
  lda              LDA against the linear probe on part 1's split
  errors           who fixes the base model's errors: synthetic, augmentation, both, neither

    python -m pipelines.analysis.make_figures                     # documents/figures/
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, SYN, AUG, MUTED = "#111111", "#e4002b", "#8a8a8a", "#c8c8c8"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.bbox": "tight",
                     "font.family": "sans-serif"})


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", type=Path, default=Path("results_archive/run2_vm/final"))
    p.add_argument("--sweeps", type=Path, default=Path("results_archive/run2_vm"))
    p.add_argument("--modal", type=Path, default=Path("results_archive/modal"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("documents/figures"))
    p.add_argument("--only", nargs="*", default=None, help="Figure names to draw (default: all)")
    return p.parse_args(argv)


def colour(name):
    if "aug" in name and "synth" in name:
        return "#7a3b47"
    if "synth" in name:
        return SYN
    if "aug" in name:
        return AUG
    return INK


def save(fig, args, name):
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(args.out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print(f"  wrote {name}")


def first(*paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


# ---------------------------------------------------------------- figures

def fig_scenarios(args):
    s = pd.read_csv(args.final / "summary_mean_std.csv")
    groups = [("Final layer (frozen CLIP)", "linear_"), ("Full fine-tuning", "finetune_"),
              ("Zero-shot + helper", "zeroshot__")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.4), sharex=True, layout="constrained")
    for ax, (title, prefix) in zip(axes, groups):
        g = s[s.name.str.startswith(prefix)].sort_values("test_accuracy_mean")
        ax.barh(g.label.astype(str) + "  " + g.name.str.replace(prefix, "", regex=False), g.test_accuracy_mean * 100,
                xerr=g.test_accuracy_std * 100, color=[colour(n) for n in g.name], error_kw={"lw": 0.8})
        ax.set_title(title)
        ax.set_xlim(30, 62)
        ax.set_xlabel("Test accuracy (%)")
    z = s.loc[s.name == "zeroshot", "test_accuracy_mean"]
    if len(z):
        fig.text(0.01, -0.04, f"Zero-shot CLIP: {z.iloc[0] * 100:.1f}%. Mean ± std over seeds (5; 10 for full fine-tuning).",
                 fontsize=8, color=AUG)
    return fig


PAIRS = [("2", "1", "synthetic mixed in, final layer"), ("3", "1", "synthetic helper, final layer"),
         ("5", "4", "synthetic mixed in, fine-tuning"), ("8", "4", "synthetic helper, fine-tuning"),
         ("3", "2", "helper vs mixing, final layer"), ("8", "5", "helper vs mixing, fine-tuning"),
         ("2A", "2", "augmentation vs synthetic, mixed (FL)"), ("5A", "5", "augmentation vs synthetic, mixed (FT)"),
         ("3C", "3", "augmentation vs synthetic, helper (FL)"), ("8C", "8", "augmentation vs synthetic, helper (FT)"),
         ("2AS", "2A", "synthetic on top of augmentation (FL)"), ("5AS", "5A", "synthetic on top of augmentation (FT)")]


def fig_paired(args):
    runs = pd.read_csv(args.final / "summary.csv")
    runs["label"] = runs["label"].astype(str)
    acc = runs.pivot_table(index="seed", columns="label", values="test_accuracy") * 100
    rows = []
    for a, b, text in PAIRS:
        if a in acc and b in acc:
            d = (acc[a] - acc[b]).dropna()
            rows.append((f"{a} − {b}: {text}", d.mean(), d.std(), int((d > 0).sum()), len(d), a))
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(rows) + 0.8))
    for i, (text, m, sd, wins, n, a) in enumerate(rows[::-1]):
        ax.barh(i, m, xerr=sd, color=colour({"2A": "aug", "5A": "aug", "3C": "aug", "8C": "aug"}.get(a, "synth")),
                error_kw={"lw": 0.8, "ecolor": AUG})
        ax.text(max(m + sd, 0) + 0.15, i, f"{wins}/{n}", va="center", fontsize=8, color=AUG)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Difference in test accuracy, same seed (points); right: seeds where the first wins")
    return fig


def fig_cost_accuracy(args):
    c = pd.read_csv(args.final / "costs.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for _, r in c.iterrows():
        if r["name"] == "zeroshot":
            continue
        x = r["train_flops"] / 1e15
        ax.scatter(x, r["test_accuracy"] * 100, color=colour(r["name"]), s=22, zorder=3)
        ax.annotate(str(r["label"]), (x, r["test_accuracy"] * 100), xytext=(3, 2), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Training compute per run (PFLOPs, log scale)")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy against training compute")
    one_off = [col for col in c.columns if "one_off" in col and "flops" in col]
    if one_off:
        v = c[one_off[0]].max() / 1e15
        ax.text(0.02, 0.02, f"Making the DataDream images: {v:,.0f} PFLOPs once (not shown)", transform=ax.transAxes,
                fontsize=7, color=AUG)
    return fig


def fig_sweeps(args):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, (prefix, values, xlabel) in zip(axes, [("loss_weight_", [0.1, 0.25, 0.5, 0.75], "Synthetic share of the loss"),
                                                   ("synth_per_class_", [50, 100, 200], "DataDream images per species")]):
        for name, lab in (("linear_real_synth", "2 mixed"), ("zeroshot__helper_real_synth", "7 zero-shot + helper"),
                          ("linear_real__helper_synth", "3 helper"), ("linear_synth", "S synthetic only")):
            xs, ys, es = [], [], []
            for v in values:
                path = first(args.sweeps / f"{prefix}{v}" / "summary_mean_std.csv") if not (
                    (prefix == "loss_weight_" and v == 0.5) or (prefix == "synth_per_class_" and v == 200)) \
                    else args.final / "summary_mean_std.csv"
                if path is None or not path.exists():
                    continue
                s = pd.read_csv(path)
                row = s[s.name == name]
                if len(row):
                    xs.append(v), ys.append(row.test_accuracy_mean.iloc[0] * 100), es.append(row.test_accuracy_std.iloc[0] * 100)
            if len(xs) > 1:
                ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.2, capsize=2, label=lab)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy (%)")
        ax.legend(fontsize=7, frameon=False)
    return fig


def fig_calibration(args):
    files = [(name, first(*(args.modal / run / f"calib_{name}" / "calibration_controls.csv" for run in ("run5", "run4"))))
             for name in ("finetune", "linear")]
    files = [(n, p) for n, p in files if p is not None]
    if not files:
        raise FileNotFoundError("calibration_controls.csv")
    methods = ["main", "uniform_best", "helper_synth", "helper_aug", "main_ts", "main_ts_synthetic",
               "main_ts_synthetic_centred", "main_ts+helper_synth"]
    fig, axes = plt.subplots(1, len(files), figsize=(4.2 * len(files), 3), squeeze=False)
    for ax, (setting, path) in zip(axes[0], files):
        s = pd.read_csv(path)
        s = s[s.method.isin(methods)].set_index("method").reindex([m for m in methods if m in set(s.method)])
        ax.barh(s.index[::-1], s.ece_mean[::-1], xerr=s.ece_std[::-1], error_kw={"lw": 0.8},
                color=[SYN if "synth" in m and "ts" not in m else AUG if "aug" in m else INK for m in s.index[::-1]])
        ax.set_title({"finetune": "Fine-tuned CLIP (4, 8, 8C)", "linear": "Frozen CLIP (1, 3, 3C)"}[setting])
        ax.set_xlabel("Expected calibration error (%)")
    return fig


def fig_quality(args):
    o = pd.read_csv(args.modal / "run4" / "quality" / "synthetic_quality_overview.csv", index_col=0)
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))
    panels = [("fidelity_ratio", "Distance to species centre\n(1 = like a new real photo)", ["val", "synthetic", "augmented"]),
              ("pairwise_dist", "Spread within a species\n(mean pairwise distance)", ["heldout", "train", "synthetic", "augmented"]),
              ("near_copy", "Near copies of a training photo\n(share)", ["test", "synthetic", "augmented"])]
    names = {"val": "real (new)", "test": "real (new)", "heldout": "real (held out)", "train": "real (training)",
             "synthetic": "DataDream", "augmented": "augmented"}
    for ax, (measure, title, cols) in zip(axes, panels):
        vals = [o.loc[measure, c] for c in cols]
        ax.bar([names[c] for c in cols], vals, color=[SYN if c == "synthetic" else AUG if c == "augmented" else INK for c in cols])
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
    div = first(args.results / "diversity" / "diversity_overview.csv", args.modal / "diversity" / "diversity_overview.csv")
    if div:
        d = pd.read_csv(div, index_col=0)
        print("   (diversity pools:", d.round(3).to_dict(), ")")
    return fig


def fig_continual(args):
    frozen = first(args.results / "continual" / "v2_stages2" / "frozen_runs.csv")
    routers = first(args.results / "continual" / "routers_stages2" / "router_runs.csv")
    ft = first(args.modal / "continual_ft" / "ft_runs.csv")
    if not (frozen or ft):
        raise FileNotFoundError("continual runs")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    keep = {"head_none", "head_real_all", "head_real_k2", "head_real_k5", "head_real_k10", "head_stats",
            "head_synth", "head_synth_distill", "router_lda_species", "ft_none", "ft_real_all", "ft_real_k10",
            "ft_stats", "ft_synth", "ft_synth_distill", "freeze_stats", "freeze_real_k10", "freeze_synth"}
    for path, marker, label in ((frozen, "o", "frozen CLIP"), (routers, "o", "frozen CLIP"), (ft, "s", "fine-tuned CLIP")):
        if not path:
            continue
        r = pd.read_csv(path)
        r = r[r.method.isin(keep)]
        g = r.groupby("method").agg(acc=("accuracy", "mean"), mb=("kept_bytes", "mean"))
        for m, row in g.iterrows():
            x = max(row.mb / 1e6, 0.005)
            c = SYN if "synth" in m else INK if "real" in m else "#1f6f8b" if ("stats" in m or "lda" in m) else AUG
            ax.scatter(x, row.acc * 100, marker=marker, color=c, s=26, zorder=3,
                       facecolors="none" if marker == "s" else c)
            ax.annotate(m, (x, row.acc * 100), xytext=(3, 2), textcoords="offset points", fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("Memory kept for old species (MB, log; 0 shown at 0.005)")
    ax.set_ylabel("Accuracy on all 30 species (%)")
    ax.set_title("Continual learning, 2 stages: filled = frozen CLIP, open squares = fine-tuned")
    return fig


def fig_drift(args):
    path = first(args.results / "drift", args.modal / "drift")
    if path is None:
        raise FileNotFoundError("drift_runs.csv")
    runs = pd.read_csv(path / "drift_runs.csv")
    est = pd.read_csv(path / "drift_estimates_summary.csv", index_col=0)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    probes = ["stale", "sdc", "kept1_aug", "synth", "synth_direct", "oracle"]
    g = runs.groupby("method").accuracy.agg(["mean", "std"]) * 100
    x = np.arange(len(probes))
    for off, kind, col in ((-0.2, "head", AUG), (0.2, "lda", INK)):
        vals = [g.loc[f"{kind}_{p}"] if f"{kind}_{p}" in g.index else pd.Series({"mean": np.nan, "std": np.nan}) for p in probes]
        axes[0].bar(x + off, [v["mean"] for v in vals], 0.4, yerr=[v["std"] for v in vals], color=col, label=kind,
                    error_kw={"lw": 0.8})
    for ref, ls in (("lda_frozen", "--"), ("ft_none", ":")):
        if ref in g.index:
            axes[0].axhline(g.loc[ref, "mean"], color=SYN if ref == "lda_frozen" else AUG, ls=ls, lw=1, label=ref)
    axes[0].set_xticks(x, probes, rotation=25, ha="right")
    axes[0].set_ylabel("Accuracy, all species (%)")
    axes[0].set_ylim(0, 70)
    axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    axes[0].set_title("Correcting stored statistics after fine-tuning")
    e = est.reindex([p for p in probes if p in est.index])
    axes[1].bar(e.index, 1 - e.mean_error_vs_stale, color=[SYN if "synth" in p else INK for p in e.index])
    axes[1].set_ylabel("Share of the drift corrected\n(1 − error / stale error)")
    axes[1].set_xticks(range(len(e)), e.index, rotation=25, ha="right")
    axes[1].set_title("How good each drift estimate is")
    return fig


def fig_gap(args):
    d = json.loads((args.results / "gap" / "gap_directions.json").read_text())
    stab = first(args.results / "drift" / "gap_stability.csv", args.modal / "drift" / "gap_stability.csv")
    fig, axes = plt.subplots(1, 2 if stab else 1, figsize=(9 if stab else 4.5, 2.8), squeeze=False)
    ax = axes[0][0]
    items = [("split-half reliability", d["split_half_cos_mean"]), ("species vs others' mean", d["loo_cos_mean"]),
             ("between two species", d["pairwise_cos_mean"]), ("random directions", d["random_abs_cos_mean"])]
    ax.barh([i[0] for i in items][::-1], [i[1] for i in items][::-1], color=[AUG, SYN, SYN, INK])
    ax.set_xlabel("Cosine")
    ax.set_title("Real − DataDream gap is shared (frozen CLIP)")
    if stab:
        s = pd.read_csv(stab)
        s = s[~s.encoders.str.contains("shared")]
        ax = axes[0][1]
        for i, (pair, col) in enumerate((("real-synth", SYN), ("real-aug", AUG))):
            g = s[s.pair == pair].groupby("encoders", sort=False).cos_mean.mean()
            ax.bar(np.arange(len(g)) + (i - 0.5) * 0.4, g.values, 0.4, color=col, label=pair)
            ax.set_xticks(np.arange(len(g)), g.index)
        ax.set_ylabel("Cosine of the gap between encoders")
        ax.set_title("Does the gap survive fine-tuning?")
        ax.legend(fontsize=7, frameon=False)
    return fig


def fig_lda(args):
    s = pd.read_csv(args.results / "lda" / "lda_summary.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    s = s.sort_values("accuracy_mean")
    ax.barh(s.index, s.accuracy_mean, xerr=s.accuracy_std.fillna(0), color=[colour(m) for m in s.index],
            error_kw={"lw": 0.8})
    ax.set_xlim(45, 58)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("LDA against the linear probe (frozen CLIP, part 1 split)")
    return fig


def fig_errors(args):
    t = pd.read_csv(args.results / "errors" / "three_way.csv")
    t = t[t.augmented.notna()]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1))
    labels = [f"{r.base} → {r.synthetic.replace(r.base, '').strip('_') or r.synthetic}" for r in t.itertuples()]
    left = np.zeros(len(t))
    for col, c, lab in (("fixed_both", "#7a3b47", "fixed by both"), ("fixed_synthetic_only", SYN, "synthetic only"),
                        ("fixed_augmented_only", AUG, "augmentation only"), ("fixed_neither", MUTED, "neither")):
        ax.barh(labels, t[col], left=left, color=c, label=lab)
        left += t[col].to_numpy()
    if "fixed_by_other_seed" in t:
        ax.scatter(t.fixed_by_other_seed, labels, marker="|", color=INK, s=120, label="fixed by reseeding (noise)", zorder=3)
    ax.set_xlabel("Test photos the base gets wrong (mean over seeds)")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    return fig


FIGURES = {"scenarios": fig_scenarios, "paired": fig_paired, "cost_accuracy": fig_cost_accuracy, "sweeps": fig_sweeps,
           "calibration": fig_calibration, "quality": fig_quality, "continual": fig_continual, "drift": fig_drift,
           "gap": fig_gap, "lda": fig_lda, "errors": fig_errors}


def main(argv=None):
    args = parse_args(argv)
    missing = []
    for name, draw in FIGURES.items():
        if args.only and name not in args.only:
            continue
        try:
            save(draw(args), args, name)
        except (FileNotFoundError, KeyError) as e:
            plt.close("all")
            missing.append(f"{name} ({e})")
    if missing:
        print("Not drawn (inputs missing):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()
