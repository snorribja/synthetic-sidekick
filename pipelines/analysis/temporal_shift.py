"""How well does each configuration hold up a year later? Validation photos are from 2022, test
photos from 2023, so val - test is a built-in measure of the temporal shift. No new runs: it reads
the run files of a results folder.

Validation has 20 photos per species and test is unbalanced, so the drop is measured against
balanced test accuracy (mean of per-species accuracy): otherwise the class mix would pass for a
year effect. Plain test accuracy is reported too.

Caveat: every trained configuration picks its checkpoint (and helper weight) on validation, so its
validation accuracy is optimistic and its drop slightly overstated; zero-shot picks nothing and is
the clean reference. Comparisons between trained configurations share that bias roughly equally.

Paired comparisons use the same seed (same real batches) in both configurations.

    python -m pipelines.analysis.temporal_shift --results results_archive/run2_vm/final
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

PAIRS = [  # (question, baseline, other)
    ("mixing synthetic, final layer", "linear_real", "linear_real_synth"),
    ("helper on synthetic, final layer", "linear_real", "linear_real__helper_synth"),
    ("mixing augmentation, final layer", "linear_real", "linear_real_aug"),
    ("helper on augmentation, final layer", "linear_real", "linear_real__helper_aug"),
    ("helper vs mixing (synthetic), final layer", "linear_real_synth", "linear_real__helper_synth"),
    ("synthetic vs augmentation mixed, final layer", "linear_real_aug", "linear_real_synth"),
    ("synthetic on top of augmentation, final layer", "linear_real_aug", "linear_real_aug_synth"),
    ("mixing synthetic, full fine-tuning", "finetune_real", "finetune_real_synth"),
    ("helper on synthetic, full fine-tuning", "finetune_real", "finetune_real__helper_synth"),
    ("mixing augmentation, full fine-tuning", "finetune_real", "finetune_real_aug"),
    ("helper on augmentation, full fine-tuning", "finetune_real", "finetune_real__helper_aug"),
    ("helper vs mixing (synthetic), full fine-tuning", "finetune_real_synth", "finetune_real__helper_synth"),
    ("synthetic vs augmentation mixed, full fine-tuning", "finetune_real_aug", "finetune_real_synth"),
    ("synthetic on top of augmentation, full fine-tuning", "finetune_real_aug", "finetune_real_aug_synth"),
    ("synthetic in zero-shot helper", "zeroshot__helper_real", "zeroshot__helper_real_synth"),
    ("augmentation in zero-shot helper", "zeroshot__helper_real", "zeroshot__helper_real_aug"),
]


def load_runs(folder):
    rows = []
    for path in sorted(folder.glob("*_seed*.json")):
        d = json.loads(path.read_text())
        val = d.get("combined_val_accuracy", d.get("main_val_accuracy"))
        per_class = np.array(d["test_per_class_accuracy"], dtype=float)
        rows.append({"scenario": d["name"], "label": d["label"], "seed": d["seed"],
                     "val": 100 * val, "test": 100 * d["test_accuracy"],
                     "test_balanced": 100 * np.nanmean(per_class)})
    df = pd.DataFrame(rows)
    df["drop"] = df["val"] - df["test_balanced"]
    df["retained"] = df["test_balanced"] / df["val"]  # share of 2022 accuracy kept in 2023
    return df


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"))
    p.add_argument("--out", type=Path, default=None, help="Default: <results>/temporal_shift*.csv")
    args = p.parse_args(argv)
    out = args.out or args.results
    df = load_runs(args.results)

    summary = df.groupby(["label", "scenario"])[["val", "test", "test_balanced", "drop", "retained"]] \
        .agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary["n_seeds"] = df.groupby(["label", "scenario"]).size()
    summary = summary.sort_values("drop_mean")
    summary.to_csv(out / "temporal_shift.csv")

    rows = []
    for question, base, other in PAIRS:
        a = df[df.scenario == base].set_index("seed")
        b = df[df.scenario == other].set_index("seed")
        seeds = a.index.intersection(b.index)
        if len(seeds) < 2:
            continue
        d_drop = b.loc[seeds, "drop"] - a.loc[seeds, "drop"]
        d_test = b.loc[seeds, "test_balanced"] - a.loc[seeds, "test_balanced"]
        d_val = b.loc[seeds, "val"] - a.loc[seeds, "val"]
        t = ttest_rel(b.loc[seeds, "drop"], a.loc[seeds, "drop"])
        try:
            w = wilcoxon(d_drop).pvalue
        except ValueError:
            w = np.nan
        rows.append({"question": question, "baseline": base, "other": other, "n_seeds": len(seeds),
                     "val_change": d_val.mean(), "test_balanced_change": d_test.mean(),
                     "drop_change_mean": d_drop.mean(), "drop_change_std": d_drop.std(),
                     "drop_change_t_p": t.pvalue, "drop_change_wilcoxon_p": w,
                     "seeds_with_smaller_drop": int((d_drop < 0).sum())})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out / "temporal_shift_pairs.csv", index=False)

    pd.set_option("display.width", 200)
    cols = ["val_mean", "test_balanced_mean", "test_mean", "drop_mean", "drop_std", "retained_mean", "n_seeds"]
    print("Per configuration (accuracy %, drop = 2022 val - 2023 balanced test):")
    print(summary[cols].round(2).to_string())
    print("\nPaired by seed (change = other - baseline; negative drop_change = holds up better):")
    print(pairs.drop(columns=["baseline", "other"]).round(3).to_string(index=False))
    print(f"\nWrote {out}/temporal_shift.csv and temporal_shift_pairs.csv")


if __name__ == "__main__":
    main()
