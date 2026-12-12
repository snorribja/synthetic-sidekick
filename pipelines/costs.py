"""Compute cost of every scenario in one table: its own training, plus the one-off cost of its data.

    python -m pipelines.costs [--results results]

run_all writes this at the end of a run; run it again on its own after
synthetic_cost.py adds the DataDream numbers. Reads results/summary.csv (one row
per run) and the cost.json beside each image set, and writes results/costs.csv,
one row per scenario (means over seeds):

- train_*: the scenario's own training (everything before the test set), from its runs:
  FLOPs (split into main_training, feature_extraction, helper_training, validation,
  zeroshot_head), seconds and peak GPU memory.
- inference_*: cost per test image (encoder + head, + helper if any).
- data_*: one-off cost of the extra images it uses (DataDream training + generation,
  augmentation; 0 for real images). This cost is paid once and
  shared by every scenario that uses the same set; data_shared_by says how many.
- total_flops / total_seconds: data + own training, i.e. the cost of that scenario
  if it were the only one run.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

FLOP_PARTS = ["main_training", "feature_extraction", "helper_training", "validation", "zeroshot_head"]
MEAN_COLUMNS = {
    "test_accuracy": "test_accuracy",
    "test_macro_f1": "test_macro_f1",
    "flops_train_total": "train_flops",
    **{f"flops_{part}": f"train_flops_{part}" for part in FLOP_PARTS},
    "train_seconds": "train_seconds",
    "main_training_seconds": "train_seconds_main_training",
    "feature_extraction_seconds": "train_seconds_feature_extraction",
    "helper_training_seconds": "train_seconds_helper_training",
    "train_peak_gpu_mb": "train_peak_gpu_mb",
    "flops_inference_per_image": "inference_flops_per_image",
    "inference_ms_per_image": "inference_ms_per_image",
}


def data_cost(row):
    """(name of the extra data, its cost.json contents or None, note) for one run's row."""
    folder = row.get("synthetic_dir")
    if isinstance(folder, str) and folder:
        path = Path(folder) / "cost.json"
        if not path.exists():
            return row.get("synthetic_set"), None, f"no {path} yet (run synthetic_cost.py / make_augmented.py)"
        cost = json.loads(path.read_text())
        return cost.get("set", row.get("synthetic_set")), cost, ""
    if row.get("real_set") == "extended":
        return "extra real", {"flops_total": 0, "gpu_seconds_total": 0}, "real images: no compute, but they must be collected"
    return "none", {"flops_total": 0, "gpu_seconds_total": 0}, ""


def build(runs):
    """One row per scenario from the per-run rows of summary.csv."""
    present = [c for c in MEAN_COLUMNS if c in runs]
    table = runs.groupby("name", sort=False)[present].mean().rename(columns=MEAN_COLUMNS)
    first = runs.groupby("name", sort=False).first()
    table.insert(0, "n_seeds", runs.groupby("name", sort=False).size())
    table.insert(0, "label", first["label"])

    data = {name: data_cost(row) for name, row in first.iterrows()}
    table["data"] = [data[name][0] for name in table.index]
    table["data_flops"] = [cost["flops_total"] if cost else None for _, cost, _ in data.values()]
    table["data_gpu_seconds"] = [cost.get("gpu_seconds_total") if cost else None for _, cost, _ in data.values()]
    shared = table.loc[~table["data"].isin(["none", "extra real"]), "data"].value_counts()
    table["data_shared_by"] = [int(shared.get(d, 0)) or None for d in table["data"]]
    table["total_flops"] = table["data_flops"] + table.get("train_flops", 0)
    table["total_seconds"] = table["data_gpu_seconds"] + table.get("train_seconds", 0)
    table["note"] = [data[name][2] for name in table.index]
    return table.reset_index()


def write_costs(runs, out_dir):
    table = build(runs)
    table.to_csv(out_dir / "costs.csv", index=False)
    print(f"\nWrote {out_dir / 'costs.csv'}  (FLOPs: own training / data, one-off and shared / per test image)")
    for _, r in table.iterrows():
        data = "no extra data" if r["data"] == "none" else (
            f"{r['data']}: " + ("?" if pd.isna(r["data_flops"]) else f"{r['data_flops']:.2e}"))
        print(f"  {r['label']:>3s} {r['name']:30s} train {r.get('train_flops', float('nan')):.2e}   "
              f"{data:28s} inference {r.get('inference_flops_per_image', float('nan')):.2e}")
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    summary = args.results / "summary.csv"
    if not summary.exists():
        raise SystemExit(f"No {summary}: run python -m pipelines.run_all first")
    write_costs(pd.read_csv(summary), args.results)


if __name__ == "__main__":
    main()
