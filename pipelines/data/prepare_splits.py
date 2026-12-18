"""Build the shared train/val/test splits used by every scenario.

Two kinds of dataset are supported:

FungiTastic (--metadata): observations from 2022 are split into train and
validation sets, and observations from 2023 form the test set. All photos from
one observation stay in the same split.

    python -m pipelines.data.prepare_splits \
        --metadata path/to/FungiTastic-Mini-Train.csv path/to/FungiTastic-Mini-Val.csv \
                   path/to/FungiTastic-Mini-Test.csv \
        --image-root path/to/val-images path/to/test-images \
        --max-classes 30 --shots 16 --max-val-per-class 20

--image-root takes one or more folders; each filename is looked up in them in
the order given (FungiTastic filenames are unique across its splits).

One folder per class (--image-folder), e.g. Indian Food Images (2026): each
class's images are split at random into train, val and test. Exact duplicate
files and files that cannot be opened are dropped first, so a copy of a test
image cannot end up in training.

    python -m pipelines.data.prepare_splits --image-folder path/to/Images --max-classes 30 --shots 16

Only classes present in train, val and test are kept. With --max-val-per-class,
whole observations are held out for validation until a class has that many
images, and a class is kept only if it reaches that number and still has
--shots different observations left for training. With --shots, the training split is exactly that many images
per class, spread over as many observations as possible; these same images are
linked into <export-train-dir>/seed<seed>/<class>/ for DataDream, so the
generator and the classifier see the same real training images.

The CLIP and DataDream prompt is saved as prompt.txt: "a <domain> photo of a {}",
which is DataDream's own one-template format.
"""
import argparse
import hashlib
import os
import shutil
from itertools import chain, zip_longest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Column names in the FungiTastic metadata CSVs.
SPECIES, OBSERVATION, YEAR, FILENAME = "species", "observationID", "year", "filename"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", nargs="+", help="FungiTastic metadata CSV file(s)")
    source.add_argument("--image-folder", help="Dataset stored as <class>/<image>")
    p.add_argument("--image-root", nargs="+",
                   help="FungiTastic only: folder(s) holding the images named in the metadata, searched in order")
    p.add_argument("--out", default="data/splits", help="Where to write the split CSVs")
    p.add_argument("--val-fraction", type=float, default=0.2,
                   help="Share of each class's observations/images held out for validation "
                        "(not used with --max-val-per-class)")
    p.add_argument("--test-fraction", type=float, default=0.2,
                   help="--image-folder only: share of each class's images used for testing")
    p.add_argument("--max-classes", "--max-species", type=int, help="Randomly keep at most this many eligible classes")
    p.add_argument("--shots", type=int, help="Real training images per class (e.g. 16); default keeps all")
    p.add_argument("--max-val-per-class", type=int,
                   help="Validation images per class: hold out whole observations until a class has this many, "
                        "and drop classes that cannot reach it; default holds out --val-fraction")
    p.add_argument("--domain", help='Word for the prompt "a <domain> photo of a {}" (default: fungus or food)')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--export-train-dir", default="data/real",
                   help="Link the real training images here as seed<seed>/<class>/<image>, for DataDream")
    args = p.parse_args()
    if args.metadata and not args.image_root:
        p.error("--metadata needs --image-root")
    return args


def hold_out(rows, fraction, rng):
    """Pick a share of each class's groups (at least one, never all) to hold out."""
    held = set()
    for _, groups in rows.groupby("class")["group"]:
        groups = rng.permutation(np.asarray(groups.unique(), dtype=object))
        held.update(groups[:min(len(groups) - 1, max(1, round(len(groups) * fraction)))])
    return rows["group"].isin(held)


def hold_out_images(rows, n, rng):
    """For each class, hold out whole groups in random order until they hold at least n images (never every group)."""
    held = set()
    for _, class_rows in rows.groupby("class"):
        sizes = class_rows.groupby("group").size()
        total = 0
        for group in rng.permutation(np.asarray(sizes.index, dtype=object))[:-1]:
            if total >= n:
                break
            held.add(group)
            total += sizes[group]
    return rows["group"].isin(held)


def find_images(filenames, roots):
    """Full path of each filename in the first root folder that has it, or None."""
    where = {}
    for root in roots:
        if not Path(root).is_dir():
            raise SystemExit(f"--image-root folder not found: {root}")
        for name in os.listdir(root):
            where.setdefault(name, str(Path(root) / name))
    return [where.get(name) for name in filenames]


def spread_sample(rows, n, rng):
    """Up to n rows per class, taking one image from each group in turn so the picks span many groups."""
    picked = []
    for _, class_rows in rows.groupby("class"):
        groups = rng.permutation(np.asarray(class_rows["group"].unique(), dtype=object))
        per_group = [rng.permutation(class_rows.index[class_rows["group"] == g]) for g in groups]
        order = [i for i in chain.from_iterable(zip_longest(*per_group)) if i is not None]
        picked.extend(order[:n])
    return rows.loc[sorted(picked)]


def fungitastic(args):
    """Rows of (path, class, group); test is decided by year."""
    df = pd.concat([pd.read_csv(path) for path in args.metadata], ignore_index=True)
    df = df.dropna(subset=[SPECIES, OBSERVATION, YEAR, FILENAME]).drop_duplicates(FILENAME)
    df = pd.DataFrame({"path": find_images(df[FILENAME], args.image_root),
                       "class": df[SPECIES].values, "group": df[OBSERVATION].values, "year": df[YEAR].values})
    exists = df["path"].notna()
    if not exists.all():
        print(f"Skipping {(~exists).sum()} images that are missing on disk")
        df = df[exists]
    trainval, test = df[df["year"] == 2022], df[df["year"] == 2023]
    return trainval, test[~test["group"].isin(trainval["group"])]


def file_digest(path):
    """MD5 of the file, or None if it is not a readable image."""
    try:
        with Image.open(path) as image:
            image.verify()
    except Exception:
        return None
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_image_folder(args):
    """Rows of (path, class, group) for every readable, non-duplicate image; the group is the file's MD5."""
    root = Path(args.image_folder)
    rows = [(str(path), class_dir.name)
            for class_dir in sorted(p for p in root.iterdir() if p.is_dir())
            for path in sorted(class_dir.rglob("*")) if path.suffix.lower() in IMAGE_EXTENSIONS]
    df = pd.DataFrame(rows, columns=["path", "class"])
    print(f"Found {len(df)} images in {df['class'].nunique()} class folders; checking files...")
    df["group"] = [file_digest(path) for path in df["path"]]
    broken = df["group"].isna()
    duplicated = df["group"].duplicated() & ~broken
    print(f"Dropping {broken.sum()} unreadable images and {duplicated.sum()} exact duplicates")
    return df[~broken & ~duplicated]


def image_folder(args, rng):
    """Rows of (path, class, group); each image is its own group and test is a random share per class."""
    df = load_image_folder(args)
    is_test = hold_out(df, args.test_fraction, rng)
    return df[~is_test], df[is_test]


def export_for_datadream(train, export_dir, seed):
    """Link each class's training images into <export_dir>/seed<seed>/<class>/, replacing any earlier export."""
    root = Path(export_dir) / f"seed{seed}"
    if root.exists():
        shutil.rmtree(root)
    for name, rows in train.groupby("class"):
        (root / name).mkdir(parents=True)
        for i, path in enumerate(rows["path"]):
            (root / name / f"{i:03d}_{Path(path).name}").symlink_to(Path(path).resolve())
    print(f"Linked {len(train)} real training images into {root}")


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    trainval, test = fungitastic(args) if args.metadata else image_folder(args, rng)

    # A class needs at least 2 groups in train+val (one for each) and one in test.
    groups = trainval.groupby("class")["group"].nunique()
    eligible = sorted(set(groups[groups >= 2].index) & set(test["class"]))
    trainval = trainval[trainval["class"].isin(eligible)]
    if args.max_val_per_class:
        is_val = hold_out_images(trainval, args.max_val_per_class, rng)
    else:
        is_val = hold_out(trainval, args.val_fraction, rng)
    train, val = trainval[~is_val], trainval[is_val]

    # Enough left for --shots training images from different groups, and the full validation count.
    train_groups = train.groupby("class")["group"].nunique()
    val_images = val["class"].value_counts()
    eligible = [name for name in eligible
                if train_groups.get(name, 0) >= (args.shots or 1)
                and val_images.get(name, 0) >= (args.max_val_per_class or 1)]
    print(f"{len(eligible)} classes have enough images for train, val and test")
    if args.max_classes and len(eligible) > args.max_classes:
        eligible = sorted(rng.choice(eligible, args.max_classes, replace=False))
    if not eligible:
        raise SystemExit("No class has enough images for train, val and test")
    label = {name: i for i, name in enumerate(eligible)}

    train, val, test = (rows[rows["class"].isin(label)] for rows in (train, val, test))
    if args.shots:
        train = spread_sample(train, args.shots, rng)
    if args.max_val_per_class:
        val = spread_sample(val, args.max_val_per_class, rng)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    domain = args.domain or ("fungus" if args.metadata else "food")
    (out / "prompt.txt").write_text(f"a {domain} photo of a {{}}\n")
    pd.DataFrame({"label": range(len(eligible)), "name": eligible}).to_csv(out / "classes.csv", index=False)
    for split, rows in {"train": train, "val": val, "test": test}.items():
        rows = rows.assign(label=rows["class"].map(label))
        rows[["path", "label", "class", "group"]].to_csv(out / f"{split}.csv", index=False)
        print(f"{split}: {len(rows)} images, {rows['group'].nunique()} groups, {rows['class'].nunique()} classes")

    if args.export_train_dir:
        export_for_datadream(train, args.export_train_dir, args.seed)


if __name__ == "__main__":
    main()
