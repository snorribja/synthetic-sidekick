"""Make augmented copies of the real training images, for the augmentation controls (2A, 5A, 7A, 3C, 8C).

These controls ask whether synthetic images do more than ordinary data
augmentation. Each copies a scenario but uses augmented real images where it
used synthetic ones, with the same batch sizes and steps. The augmented set is
built like the synthetic set: a fixed pool of --per-class images per class
(default 200, the same as the synthetic set), saved as files with a manifest, so
every control uses the same images and results can be traced back to them.

Only the real training images (train.csv) are used: each image is resized so its
shorter side is --size pixels (close to CLIP's 224, so augmentation strengths
mean what they were designed for), then augmented with TrivialAugmentWide, which
applies one random operation (rotation, shear, colour, contrast, ...) at a random
strength and has no settings to tune. Copies are spread evenly over the images:
with 16 images and 200 per class, each image gets 12 or 13 copies.

    python -m pipelines.data.make_augmented [--per-class 200] [--out data/augmented]
"""
import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
import torchvision.transforms as T
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    p.add_argument("--out", type=Path, default=ROOT / "data/augmented")
    p.add_argument("--per-class", type=int, default=200, help="Augmented images per class (match the synthetic set)")
    p.add_argument("--size", type=int, default=256, help="Shorter side, in pixels, before augmenting")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="Replace an existing augmented set in --out")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)  # TrivialAugmentWide draws its operations from torch's generator
    rng = np.random.default_rng(args.seed)
    classes = pd.read_csv(args.splits / "classes.csv").sort_values("label")
    train = pd.read_csv(args.splits / "train.csv")

    existing = [args.out / name for name in classes["name"] if (args.out / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{args.out} already has augmented images; pass --overwrite to replace them")
    for folder in existing:
        shutil.rmtree(folder)

    start = time.perf_counter()
    resize, augment = T.Resize(args.size), T.TrivialAugmentWide()
    rows = []
    for label, name in zip(classes["label"], classes["name"]):
        paths = train.loc[train["class"] == name, "path"].tolist()
        if not paths:
            raise SystemExit(f"No training images for {name} in {args.splits / 'train.csv'}")
        copies = np.full(len(paths), args.per_class // len(paths))
        copies[rng.choice(len(paths), args.per_class % len(paths), replace=False)] += 1
        (args.out / name).mkdir(parents=True)
        for i, (path, n) in enumerate(zip(paths, copies)):
            with Image.open(path) as image:
                base = resize(image.convert("RGB"))
            for k in range(n):
                filename = f"{i:03d}_{k:02d}.jpg"
                augment(base).save(args.out / name / filename, quality=95)
                rows.append({"path": f"{name}/{filename}", "label": label, "class": name, "source": path})
        print(f"  {name}: {sum(copies)} images from {len(paths)} real images")

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.out / "manifest.csv", index=False)
    info = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": "TrivialAugmentWide (torchvision defaults) after resizing the shorter side",
        "settings": {"per_class": args.per_class, "size": args.size, "seed": args.seed},
        "torchvision_version": torchvision.__version__,
        "real_train_split_md5": hashlib.md5((args.splits / "train.csv").read_bytes()).hexdigest(),
        "images_per_class": manifest.groupby("class").size().to_dict(),
    }
    (args.out / "generation.json").write_text(json.dumps(info, indent=2) + "\n")
    # Compute cost, read by pipelines/costs.py. Augmentation is image processing on the CPU (PIL), which
    # FLOP counters don't measure; it is tiny next to a CLIP forward pass, so it is recorded as 0 FLOPs.
    seconds = time.perf_counter() - start
    cost = {"set": "augmented", "flops_total": 0, "gpu_seconds_total": 0,
            "parts": {"augmentation": {"flops": 0, "seconds": round(seconds, 1), "device": "cpu",
                                       "images": len(manifest)}},
            "note": "CPU image processing (PIL), not counted in FLOPs; seconds include reading and writing files"}
    (args.out / "cost.json").write_text(json.dumps(cost, indent=2) + "\n")
    print(f"Wrote {len(manifest)} augmented images for {len(classes)} classes to {args.out}")


if __name__ == "__main__":
    main()
