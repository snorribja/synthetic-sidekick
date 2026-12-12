"""Make a copy of the splits with more real training images per class (controls 1K and 4K, the 1×k curve).

Everything except train.csv is copied unchanged: the same classes, prompt,
validation and test images. The new train.csv keeps all of the original
training images (e.g. the 16 per class) and adds more from the same pool, so the
only difference is the number of real images. Extra images come first from
observations not used yet, then from the rest. Images from validation or test
observations are never used. DataDream is not retrained: it stays on the
original 16.

    python -m pipelines.extend_real --shots 64 --out data/splits_real64 \
        --metadata <the same CSVs as prepare_splits> --image-root <the same folders>

    python -m pipelines.extend_real --shots 64 --out data/splits_real64 --image-folder <path>/Images

Then run scenarios 1K and 4K with --extended-splits data/splits_real64.
"""
import argparse
import json
import shutil
from itertools import chain, zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from pipelines import tracking
from pipelines.prepare_splits import fungitastic, load_image_folder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", nargs="+", help="The FungiTastic CSVs given to prepare_splits.py")
    source.add_argument("--image-folder", help="The folder given to prepare_splits.py --image-folder")
    p.add_argument("--image-root", nargs="+", help="FungiTastic only: the folders given to prepare_splits.py")
    p.add_argument("--splits", type=Path, default=Path("data/splits"), help="The original splits")
    p.add_argument("--out", type=Path, required=True, help="Where to write the extended splits, e.g. data/splits_real64")
    p.add_argument("--shots", type=int, required=True, help="Real training images per class in total")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.metadata and not args.image_root:
        p.error("--metadata needs --image-root")
    return args


def key(path, name):
    return name, Path(path).name


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    classes = pd.read_csv(args.splits / "classes.csv").sort_values("label")
    label = dict(zip(classes["name"], classes["label"]))
    base = pd.read_csv(args.splits / "train.csv")
    held_groups = set(pd.read_csv(args.splits / "val.csv")["group"].astype(str)) | \
        set(pd.read_csv(args.splits / "test.csv")["group"].astype(str))

    # The pool the original training images came from: 2022 images (FungiTastic) or all images (folders).
    rows = fungitastic(args)[0] if args.metadata else load_image_folder(args)
    rows = rows[rows["class"].isin(label) & ~rows["group"].astype(str).isin(held_groups)]
    used = {key(path, name) for path, name in zip(base["path"], base["class"])}
    rows = rows[[key(path, name) not in used for path, name in zip(rows["path"], rows["class"])]]

    extra, short = [], {}
    for name in classes["name"]:
        need = args.shots - (base["class"] == name).sum()
        if need <= 0:
            continue
        pool = rows[rows["class"] == name]
        base_groups = set(base.loc[base["class"] == name, "group"].astype(str))
        groups = rng.permutation(np.asarray(pool["group"].unique(), dtype=object))
        groups = [g for g in groups if str(g) not in base_groups] + [g for g in groups if str(g) in base_groups]
        per_group = [rng.permutation(pool.index[pool["group"] == g]) for g in groups]
        order = [i for i in chain.from_iterable(zip_longest(*per_group)) if i is not None][:need]
        extra.append(pool.loc[order])
        if len(order) < need:
            short[name] = int((base["class"] == name).sum() + len(order))

    extra = pd.concat(extra) if extra else pd.DataFrame(columns=["path", "class", "group"])
    extra = extra.assign(label=extra["class"].map(label))[["path", "label", "class", "group"]]
    train = pd.concat([base, extra], ignore_index=True).sort_values(["label", "path"])

    args.out.mkdir(parents=True, exist_ok=True)
    for name in tracking.SPLIT_FILES:
        if name != "train.csv":
            shutil.copy2(args.splits / name, args.out / name)
    train.to_csv(args.out / "train.csv", index=False)
    counts = train.groupby("class").size()
    info = {"base_splits": str(args.splits), "base_splits_md5": tracking.splits_md5(args.splits),
            "shots": args.shots, "seed": args.seed, "images_per_class": counts.to_dict(), "short_classes": short}
    (args.out / "extension.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"train: {len(train)} images ({len(base)} original + {len(extra)} added), "
          f"{counts.min()}-{counts.max()} per class -> {args.out}")
    if short:
        print(f"Warning: {len(short)} classes have fewer than {args.shots} usable images, e.g. "
              f"{dict(list(short.items())[:3])}")


if __name__ == "__main__":
    main()
