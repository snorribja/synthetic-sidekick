"""Time and context: does each configuration hold up on test photos taken in months (or habitats,
substrates) that a species' 16 training photos never showed, and do synthetic or augmented images
help there? From the run files' test predictions and the FungiTastic metadata (CPU, no new runs).

temporal_shift.py measures the year effect (2022 validation vs 2023 test). This script splits the
2023 test photos further, per species:
  seen      the photo's <attribute> (default: month) appears among that species' training photos
  unseen    it doesn't (e.g. a species trained only on October photos, tested in August)
For each scenario: accuracy on seen and unseen photos (mean over seeds), the unseen penalty
(seen - unseen), and, paired by seed against its base (1, 4, 6), whether extra data changes the
penalty. A species-weighted version (mean over species of their own seen/unseen accuracy) guards
against a few common species dominating. Also per species: the share of test photos in unseen
months, against its year drop (validation - test accuracy).

The metadata: FungiTastic's CSVs (e.g. FungiTastic-Mini-Train.csv, -Val, -Test beside the images on
the VM, ~/datasets/FungiTastic/FungiTastic-Mini/). Joined on the image file name; month comes from a
"month" column or is parsed from "eventDate".

    python -m pipelines.analysis.temporal_analysis --metadata ~/datasets/FungiTastic/FungiTastic-Mini/*.csv
    python -m pipelines.analysis.temporal_analysis --metadata ... --attributes month habitat substrate
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel

BASES = {  # scenario -> its base (same seed)
    "linear_real_synth": "linear_real", "linear_real__helper_synth": "linear_real",
    "linear_real_aug": "linear_real", "linear_real__helper_aug": "linear_real",
    "linear_real_aug_synth": "linear_real",
    "finetune_real_synth": "finetune_real", "finetune_real__helper_synth": "finetune_real",
    "finetune_real_aug": "finetune_real", "finetune_real__helper_aug": "finetune_real",
    "finetune_real_aug_synth": "finetune_real",
    "zeroshot__helper_real_synth": "zeroshot__helper_real", "zeroshot__helper_real_aug": "zeroshot__helper_real",
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", type=Path, nargs="+", required=True, help="FungiTastic metadata CSV(s)")
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"))
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("results/temporal"))
    p.add_argument("--attributes", nargs="+", default=["month"])
    return p.parse_args(argv)


def load_metadata(paths, attributes):
    meta = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if "month" in attributes and "month" not in meta and "eventDate" in meta:
        meta["month"] = pd.to_datetime(meta["eventDate"], errors="coerce").dt.month
    name_col = next(c for c in ("filename", "image_path", "file_name", "path") if c in meta)
    meta["file"] = meta[name_col].astype(str).map(lambda s: Path(s).name)
    missing = [a for a in attributes if a not in meta]
    if missing:
        raise SystemExit(f"Metadata has no column(s) {missing}; columns: {list(meta.columns)[:40]}")
    return meta.drop_duplicates("file").set_index("file")[attributes]


def attach(split_csv, meta):
    rows = pd.read_csv(split_csv)
    rows["file"] = rows["path"].map(lambda s: Path(s).name)
    joined = rows.join(meta, on="file")
    return joined


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(args.metadata, args.attributes)
    train, test = attach(args.splits / "train.csv", meta), attach(args.splits / "test.csv", meta)
    y = test["label"].to_numpy()
    preds = {}
    for path in sorted(args.results.glob("*_seed*.json")):
        run = json.loads(path.read_text())
        if "test_predictions" in run:
            name, seed = path.stem.rsplit("_seed", 1)
            preds.setdefault(name, {})[int(seed)] = np.asarray(run["test_predictions"]) == y
    rows, paired, species_rows = [], [], []
    for attr in args.attributes:
        known = test[attr].notna().to_numpy()
        seen_values = train.dropna(subset=[attr]).groupby("label")[attr].apply(set).to_dict()
        seen = np.array([v in seen_values.get(c, set()) for c, v in zip(test["label"], test[attr])]) & known
        unseen = ~seen & known
        print(f"{attr}: {known.mean() * 100:.1f}% of test photos matched; {unseen.sum()} in an unseen {attr}, "
              f"{seen.sum()} seen")
        if not seen.any() or not unseen.any():
            print(f"  skipping {attr}: nothing to compare")
            continue
        for name, by_seed in preds.items():
            for seed, right in by_seed.items():
                per_species = [(right[(y == c) & seen].mean(), right[(y == c) & unseen].mean())
                               for c in np.unique(y) if ((y == c) & seen).any() and ((y == c) & unseen).any()]
                ps = np.array(per_species)
                rows.append({"attribute": attr, "scenario": name, "seed": seed,
                             "seen": right[seen].mean() * 100, "unseen": right[unseen].mean() * 100,
                             "penalty": (right[seen].mean() - right[unseen].mean()) * 100,
                             "penalty_species_weighted": (ps[:, 0] - ps[:, 1]).mean() * 100 if len(ps) else np.nan,
                             "species_with_both": len(ps)})
        for c in np.unique(y):
            species_rows.append({"attribute": attr, "label": c, "species": test.loc[y == c, "class"].iloc[0],
                                 "test_photos": int((y == c).sum()),
                                 "unseen_share": float(unseen[y == c].mean() * 100),
                                 "train_values": " ".join(map(str, sorted(seen_values.get(c, set()))))})
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "seen_unseen_runs.csv", index=False)
    summary = runs.groupby(["attribute", "scenario"])[["seen", "unseen", "penalty", "penalty_species_weighted"]].agg(
        ["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(args.out / "seen_unseen.csv")
    for attr in args.attributes:
        r = runs[runs.attribute == attr]
        for name, base in BASES.items():
            a = r[r.scenario == name].set_index("seed")
            b = r[r.scenario == base].set_index("seed")
            common = a.index.intersection(b.index)
            if len(common) < 2:
                continue
            for col in ("unseen", "penalty"):
                d = a.loc[common, col] - b.loc[common, col]
                paired.append({"attribute": attr, "scenario": name, "base": base, "measure": col,
                               "minus_base": d.mean(), "std": d.std(), "seeds_lower": int((d < 0).sum()),
                               "n": len(common), "p_paired_t": ttest_rel(a.loc[common, col], b.loc[common, col]).pvalue})
    pd.DataFrame(paired).to_csv(args.out / "seen_unseen_vs_base.csv", index=False)
    species = pd.DataFrame(species_rows)
    drop_path = args.results / "temporal_shift.csv"
    per_class = []
    for name in ("linear_real", "finetune_real"):
        for seed in range(10):
            p = args.results / f"{name}_seed{seed}.json"
            if p.exists():
                run = json.loads(p.read_text())
                if "test_per_class_accuracy" in run:
                    per_class.append(pd.DataFrame({"scenario": name, "label": range(len(run["test_per_class_accuracy"])),
                                                   "test_accuracy": run["test_per_class_accuracy"]}))
    if per_class:
        acc = pd.concat(per_class).groupby(["scenario", "label"]).test_accuracy.mean().unstack(0)
        species = species.join(acc, on="label")
        for attr in args.attributes:
            s = species[species.attribute == attr]
            for name in acc.columns:
                rho, pval = spearmanr(s["unseen_share"], s[name])
                print(f"{attr}: species' unseen share vs {name} test accuracy: Spearman {rho:.2f} (p {pval:.3f})")
    species.to_csv(args.out / "seen_unseen_per_species.csv", index=False)
    if drop_path.exists():
        print(f"(year shift per scenario: {drop_path})")
    pd.set_option("display.width", 200)
    print(summary.round(1).to_string())
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
