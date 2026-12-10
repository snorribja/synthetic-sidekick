"""Build the shared FungiTastic splits used by every scenario.

Observations from 2022 are split into train and validation sets, and
observations from 2023 form the test set. All photos from one observation stay
in the same split, and only species that appear in train, val and test are kept.

    python -m pipelines.prepare_splits \
        --metadata path/to/FungiTastic-Train.csv path/to/FungiTastic-Val.csv \
        --image-root path/to/images --out data/splits \
        --export-train-dir data/real
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Column names in the FungiTastic metadata CSVs.
SPECIES, OBSERVATION, YEAR, FILENAME = "species", "observationID", "year", "filename"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metadata", nargs="+", required=True, help="FungiTastic metadata CSV file(s)")
    p.add_argument("--image-root", required=True, help="Folder the metadata filenames are relative to")
    p.add_argument("--out", default="data/splits", help="Where to write train/val/test/classes CSVs")
    p.add_argument("--val-fraction", type=float, default=0.2, help="Share of each species' 2022 observations used for validation")
    p.add_argument("--max-species", type=int, help="Randomly keep at most this many eligible species")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export-train-dir", help="Also link the real training images here as <species>/<image>, for DataDream")
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.concat([pd.read_csv(path) for path in args.metadata], ignore_index=True)
    df = df.dropna(subset=[SPECIES, OBSERVATION, YEAR, FILENAME]).drop_duplicates(FILENAME)
    df["path"] = [str(Path(args.image_root) / name) for name in df[FILENAME]]
    exists = df["path"].map(os.path.exists)
    if not exists.all():
        print(f"Skipping {(~exists).sum()} images that are missing on disk")
        df = df[exists]

    trainval = df[df[YEAR] == 2022]
    test = df[df[YEAR] == 2023]
    test = test[~test[OBSERVATION].isin(trainval[OBSERVATION])]

    # A species needs at least 2 observations in 2022 (one for train, one for val) and one in 2023.
    obs_2022 = trainval.groupby(SPECIES)[OBSERVATION].nunique()
    species = sorted(set(obs_2022[obs_2022 >= 2].index) & set(test[SPECIES]))
    if args.max_species and len(species) > args.max_species:
        species = sorted(rng.choice(species, args.max_species, replace=False))
    if not species:
        raise SystemExit("No species have observations in both 2022 and 2023")
    label = {name: i for i, name in enumerate(species)}

    val_obs = set()
    for name in species:
        obs = trainval.loc[trainval[SPECIES] == name, OBSERVATION].unique()
        rng.shuffle(obs)
        n_val = min(len(obs) - 1, max(1, round(len(obs) * args.val_fraction)))
        val_obs.update(obs[:n_val])

    trainval = trainval[trainval[SPECIES].isin(label)]
    splits = {
        "train": trainval[~trainval[OBSERVATION].isin(val_obs)],
        "val": trainval[trainval[OBSERVATION].isin(val_obs)],
        "test": test[test[SPECIES].isin(label)],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"label": range(len(species)), "species": species}).to_csv(out / "classes.csv", index=False)
    for split, rows in splits.items():
        rows = rows.assign(label=rows[SPECIES].map(label))
        rows[["path", "label", SPECIES, OBSERVATION]].to_csv(out / f"{split}.csv", index=False)
        print(f"{split}: {len(rows)} images, {rows[OBSERVATION].nunique()} observations, {rows[SPECIES].nunique()} species")

    if args.export_train_dir:
        for path, name in zip(splits["train"]["path"], splits["train"][SPECIES]):
            target = Path(args.export_train_dir) / name / Path(path).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.symlink_to(Path(path).resolve())
        print(f"Linked real training images into {args.export_train_dir}")


if __name__ == "__main__":
    main()
