"""Register our dataset with the DataDream code and point its config files at our folders.

DataDream only knows the datasets written into its source: a class list
(SUBSET_NAMES, in two files) and a word for its prompt template "a {word}photo of
a {class}" (in two more files). This script adds our dataset to all four from
data/splits, and writes the two local.yaml files. It is safe to rerun: earlier
edits it made are replaced, not duplicated.

It also lets generate.py seed each class differently. DataDream calls set_seed(seed) before
every class, so image i of every class starts from the same noise; with one LoRA for all
classes that gives near-identical layouts across species. With SEED_PER_CLASS=1 in the
environment, class k is seeded with seed + 1 + k (never the original seed, so no class
repeats the original images) and the images go to a folder ending in _seedperclass. Without
it, generate.py behaves exactly as before.

    python -m pipelines.data.datadream_setup --dataset fungi

Run it after prepare_splits.py and before `bash scripts/datadream.sh train`.
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DD = ROOT / "DataDream"
MARK = "synthetic-sidekick"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="fungi", help="Name to register the dataset under in DataDream")
    p.add_argument("--splits", type=Path, default=ROOT / "data/splits")
    p.add_argument("--real-dir", type=Path, default=ROOT / "data/real", help="prepare_splits.py --export-train-dir")
    p.add_argument("--outputs", type=Path, default=ROOT / "outputs",
                   help="Where DataDream checkpoints (datadream/) and generated images (generated/) go")
    p.add_argument("--sd-dir", type=Path, default=ROOT / "models/sd2.1")
    return p.parse_args()


def domain_word(splits):
    """'fungus ' from the prompt "a fungus photo of a {}" (DataDream puts the word straight before 'photo')."""
    prompt = (splits / "prompt.txt").read_text().strip()
    match = re.fullmatch(r"a (.+) photo of a \{\}", prompt)
    if not match:
        raise SystemExit(f'prompt.txt must look like "a <word> photo of a {{}}" to match DataDream, got: {prompt!r}')
    return match.group(1) + " "


def register_classes(path, dataset, classes):
    """Append SUBSET_NAMES[dataset] = [...] at the end of the file, replacing an earlier copy."""
    text = path.read_text()
    begin, end = f"# >>> {MARK}: {dataset}", f"# <<< {MARK}: {dataset}"
    text = re.sub(rf"\n{re.escape(begin)}\n.*?\n{re.escape(end)}\n", "\n", text, flags=re.S)
    block = f"{begin}\nSUBSET_NAMES[{json.dumps(dataset)}] = {json.dumps(classes, indent=4)}\n{end}\n"
    path.write_text(text.rstrip("\n") + "\n\n" + block)


def register_word(path, dataset, word):
    """Add '"<dataset>": "<word>",' to the dataset-name dict, next to its caltech101 entry."""
    lines = [line for line in path.read_text().splitlines(keepends=True)
             if not (line.rstrip().endswith(f"# {MARK}") and f'"{dataset}":' in line)]
    anchor = next(i for i, line in enumerate(lines) if line.strip() == '"caltech101": "",')
    indent = lines[anchor][:len(lines[anchor]) - len(lines[anchor].lstrip())]
    lines.insert(anchor + 1, f"{indent}{json.dumps(dataset)}: {json.dumps(word)},  # {MARK}\n")
    path.write_text("".join(lines))


SEED_EDITS = [  # (original line, line with the edit); each edit keeps the original behaviour by default
    ('            mid2_dir += "_dswise"\n',
     '            mid2_dir += "_dswise"\n'
     '        if os.environ.get("SEED_PER_CLASS"):  # MARK\n'
     '            mid2_dir += "_seedperclass"  # MARK\n'),
    ("        set_seed(seed)\n",
     '        set_seed(seed + 1 + iters.index(classname) if os.environ.get("SEED_PER_CLASS") else seed)  # MARK\n'),
]


def patch_seed_per_class(path):
    """Apply SEED_EDITS to generate.py once (a rerun finds the edited lines and leaves them)."""
    text = path.read_text()
    for original, edited in SEED_EDITS:
        edited = edited.replace("MARK", MARK)
        if edited in text:
            continue
        if text.count(original) != 1:
            raise SystemExit(f"Can't find the line to edit in {path}: {original.strip()!r}")
        text = text.replace(original, edited)
    path.write_text(text)


def write_yaml(path, values):
    """Tiny YAML writer (JSON strings are valid YAML), so PyYAML is not needed here."""
    out = []
    for key, value in values.items():
        if isinstance(value, dict):
            out.append(f"{key}:")
            out += [f"    {json.dumps(k)}: {json.dumps(str(v))}" for k, v in value.items()]
        else:
            out.append(f"{key}: {json.dumps(str(value))}")
    path.write_text("\n".join(out) + "\n")


def main():
    args = parse_args()
    if not (DD / "DataDream").exists():
        raise SystemExit("DataDream code is missing: run `git submodule update --init` first")
    classes = pd.read_csv(args.splits / "classes.csv").sort_values("label")["name"].tolist()
    word = domain_word(args.splits)

    register_classes(DD / "DataDream/util_data.py", args.dataset, classes)
    register_classes(DD / "generate/util.py", args.dataset, classes)
    register_word(DD / "DataDream/datadream.py", args.dataset, word)
    register_word(DD / "generate/generate.py", args.dataset, word)
    patch_seed_per_class(DD / "generate/generate.py")

    sd = {"sd2.1": args.sd_dir.resolve()}
    write_yaml(DD / "DataDream/local.yaml", {"fewshot_data_dir": {args.dataset: args.real_dir.resolve()}, "model_dir": sd})
    write_yaml(DD / "generate/local.yaml", {"save_dir": (args.outputs / "generated").resolve(),
                                            "datadream_dir": (args.outputs / "datadream").resolve(), "model_dir": sd})

    seeds = sorted(p.name for p in args.real_dir.glob("seed*") if p.is_dir())
    missing = [name for name in classes if not any((args.real_dir / s / name).is_dir() for s in seeds)]
    print(f'Registered "{args.dataset}" in DataDream: {len(classes)} classes, prompt "a {word}photo of a <class>"')
    if missing:
        print(f"Warning: no training images under {args.real_dir}/seed*/ for {len(missing)} classes, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
