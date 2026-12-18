"""Copy DataDream's generated images into data/synthetic/<class>/ and record what was made.

Writes two files next to the images, both meant to be committed to git:
- manifest.csv: one row per image with its class, label and the prompt that made it.
- generation.json: the settings, the DataDream commit and a fingerprint of the
  real training split, so results can be traced back to these exact images.

    python -m pipelines.data.collect_synthetic --source <generate.py save_dir>/train --settings shots=16 ...

`bash scripts/datadream.sh collect` runs this with the right paths and settings.
"""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, required=True, help="generate.py output: <save_dir>/.../train")
    p.add_argument("--dest", type=Path, default=ROOT / "data/synthetic")
    p.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    p.add_argument("--settings", nargs="*", default=[], help="key=value pairs to record in generation.json")
    p.add_argument("--overwrite", action="store_true", help="Replace synthetic images already in --dest")
    return p.parse_args()


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    args = parse_args()
    classes = pd.read_csv(args.splits / "classes.csv").sort_values("label")["name"].tolist()
    missing = [name for name in classes if not (args.source / name).is_dir()]
    if missing:
        raise SystemExit(f"No generated images for {len(missing)} classes in {args.source}, e.g. {missing[:3]}")

    existing = [args.dest / name for name in classes if (args.dest / name).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{args.dest} already has synthetic images; pass --overwrite to replace them")
    for folder in existing:
        shutil.rmtree(folder)

    rows = []
    for label, name in enumerate(classes):
        source = args.source / name
        prompts_file = source / "prompts.json"
        prompts = json.loads(prompts_file.read_text()) if prompts_file.exists() else []
        images = sorted(source.glob("*.png"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
        (args.dest / name).mkdir(parents=True)
        for image in images:
            shutil.copy2(image, args.dest / name / image.name)
            index = int(image.stem) if image.stem.isdigit() else None
            rows.append({"path": f"{name}/{image.name}", "label": label, "class": name,
                         "prompt": prompts[index] if index is not None and index < len(prompts) else ""})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.dest / "manifest.csv", index=False)
    commit = subprocess.run(["git", "-C", str(ROOT / "DataDream"), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    info = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(args.source),
        "settings": dict(item.split("=", 1) for item in args.settings),
        "datadream_commit": commit,
        "real_train_split_md5": file_md5(args.splits / "train.csv"),
        "images_per_class": manifest.groupby("class").size().to_dict(),
    }
    (args.dest / "generation.json").write_text(json.dumps(info, indent=2) + "\n")
    counts = manifest.groupby("class").size()
    print(f"Copied {len(manifest)} images for {len(classes)} classes ({counts.min()}-{counts.max()} per class) to {args.dest}")


if __name__ == "__main__":
    main()
