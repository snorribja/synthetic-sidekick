"""Which test photos does each kind of extra data fix? An oracle breakdown of errors, from the test
predictions saved in the run files (no new runs; CPU).

For each base scenario and the two that add data to it (synthetic vs augmented, same seed):
  three_way.csv   the base's errors split by who fixes them: synthetic only, augmentation only, both,
                  neither; and the photos each breaks (base right, other wrong). With the oracle
                  accuracy of base + synthetic and base + augmentation (a photo counts as right if
                  either model gets it), i.e. how complementary the two models are. Noise floor: the
                  same counts for the base retrained with another seed (fixed_by_other_seed,
                  oracle_base_other_seed); only what exceeds it is due to the data.
  pairs.csv       the same for any pair, e.g. mixing vs helper with the same synthetic images
  genus.csv       share of errors that stay inside the right genus (first word of the Latin name):
                  do synthetic images fix the coarse errors or the fine ones?
  confusions.csv  the most frequent (true, predicted) species pairs per scenario, mean over seeds
  hard.csv        photos every scenario gets wrong in every seed, per species
  stability.csv   per scenario, the share of photos predicted the same in every seed

    python -m pipelines.analysis.error_analysis --results results_archive/run2_vm/final      # results/errors/
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

TRIPLES = [  # base, + synthetic, + augmentation
    ("linear_real", "linear_real_synth", "linear_real_aug"),
    ("linear_real", "linear_real__helper_synth", "linear_real__helper_aug"),
    ("finetune_real", "finetune_real_synth", "finetune_real_aug"),
    ("finetune_real", "finetune_real__helper_synth", "finetune_real__helper_aug"),
    ("zeroshot__helper_real", "zeroshot__helper_real_synth", "zeroshot__helper_real_aug"),
    ("linear_real_aug", "linear_real_aug_synth", None),
    ("finetune_real_aug", "finetune_real_aug_synth", None),
]
PAIRS = [  # (a, b): what b gets right that a doesn't
    ("linear_real_synth", "linear_real__helper_synth"),
    ("finetune_real_synth", "finetune_real__helper_synth"),
    ("finetune_real__helper_synth", "finetune_real_aug"),
    ("zeroshot", "linear_real"),
    ("linear_real", "finetune_real"),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"))
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--out", type=Path, default=Path("results/errors"))
    p.add_argument("--top", type=int, default=15, help="Confused pairs listed per scenario")
    return p.parse_args(argv)


def load_predictions(results):
    """{scenario: {seed: predictions array}} from every run file with test_predictions."""
    preds = {}
    for path in sorted(results.glob("*_seed*.json")):
        run = json.loads(path.read_text())
        if "test_predictions" not in run:
            continue
        name, seed = path.stem.rsplit("_seed", 1)
        preds.setdefault(name, {})[int(seed)] = np.asarray(run["test_predictions"])
    return preds


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    y = pd.read_csv(args.splits / "test.csv")["label"].to_numpy()
    classes = pd.read_csv(args.splits / "classes.csv").sort_values("label")["name"].tolist()
    genus = np.array([c.split()[0] for c in classes])
    preds = load_predictions(args.results)
    print(f"{len(preds)} scenarios with saved predictions, {len(y)} test photos")

    def seeds(*names):
        common = set.intersection(*(set(preds[n]) for n in names if n))
        return sorted(common)

    rows = []
    for base, syn, aug in TRIPLES:
        if base not in preds or syn not in preds or (aug and aug not in preds):
            continue
        for seed in seeds(base, syn, aug):
            rb = preds[base][seed] == y
            rs = preds[syn][seed] == y
            ra = preds[aug][seed] == y if aug else np.zeros_like(rb)
            wrong = ~rb
            base_seeds = sorted(preds[base])
            other_seed = base_seeds[(base_seeds.index(seed) + 1) % len(base_seeds)]
            ro = preds[base][other_seed] == y  # noise floor: the same scenario retrained with another seed
            row = {"base": base, "synthetic": syn, "augmented": aug, "seed": seed,
                   "base_errors": int(wrong.sum()),
                   "fixed_synthetic_only": int((wrong & rs & ~ra).sum()),
                   "fixed_augmented_only": int((wrong & ra & ~rs).sum()) if aug else np.nan,
                   "fixed_both": int((wrong & rs & ra).sum()) if aug else np.nan,
                   "fixed_neither": int((wrong & ~rs & ~ra).sum()) if aug else int((wrong & ~rs).sum()),
                   "broken_synthetic": int((rb & ~rs).sum()),
                   "broken_augmented": int((rb & ~ra).sum()) if aug else np.nan,
                   "fixed_by_other_seed": int((wrong & ro).sum()), "broken_by_other_seed": int((rb & ~ro).sum()),
                   "oracle_base_other_seed": float((rb | ro).mean() * 100),
                   "oracle_base_synthetic": float((rb | rs).mean() * 100),
                   "oracle_base_augmented": float((rb | ra).mean() * 100) if aug else np.nan,
                   "oracle_synthetic_augmented": float((rs | ra).mean() * 100) if aug else np.nan,
                   "accuracy_base": float(rb.mean() * 100), "accuracy_synthetic": float(rs.mean() * 100),
                   "accuracy_augmented": float(ra.mean() * 100) if aug else np.nan}
            rows.append(row)
    three = pd.DataFrame(rows)
    three.to_csv(args.out / "three_way_runs.csv", index=False)
    three_mean = three.groupby(["base", "synthetic", "augmented"], dropna=False, sort=False).mean(
        numeric_only=True).drop(columns="seed")
    three_mean.to_csv(args.out / "three_way.csv")

    rows = []
    for a, b in PAIRS:
        if a not in preds or b not in preds:
            continue
        for seed in seeds(a, b):
            ra, rb = preds[a][seed] == y, preds[b][seed] == y
            rows.append({"a": a, "b": b, "seed": seed, "b_fixes": int((~ra & rb).sum()),
                         "b_breaks": int((ra & ~rb).sum()), "both_wrong": int((~ra & ~rb).sum()),
                         "oracle": float((ra | rb).mean() * 100), "agreement": float((preds[a][seed] == preds[b][seed]).mean() * 100)})
    pairs = pd.DataFrame(rows)
    pairs.groupby(["a", "b"], sort=False).mean(numeric_only=True).drop(columns="seed").to_csv(args.out / "pairs.csv")

    rows, conf_rows, stab_rows = [], [], []
    for name, by_seed in preds.items():
        counter = Counter()
        for seed, p in by_seed.items():
            wrong = p != y
            rows.append({"scenario": name, "seed": seed, "errors": int(wrong.sum()),
                         "within_genus_share": float((genus[p[wrong]] == genus[y[wrong]]).mean() * 100)})
            counter.update(zip(y[wrong].tolist(), p[wrong].tolist()))
        for (t, q), k in counter.most_common(args.top):
            conf_rows.append({"scenario": name, "true": classes[t], "predicted": classes[q],
                              "same_genus": genus[t] == genus[q], "per_seed": k / len(by_seed)})
        stacked = np.stack(list(by_seed.values()))
        stab_rows.append({"scenario": name, "seeds": len(by_seed),
                          "same_prediction_every_seed": float((stacked == stacked[0]).all(0).mean() * 100)})
    gen = pd.DataFrame(rows).groupby("scenario").mean(numeric_only=True).drop(columns="seed")
    gen.to_csv(args.out / "genus.csv")
    pd.DataFrame(conf_rows).to_csv(args.out / "confusions.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(args.out / "stability.csv", index=False)

    every_wrong = np.ones(len(y), bool)
    for by_seed in preds.values():
        for p in by_seed.values():
            every_wrong &= p != y
    hard = pd.DataFrame({"label": y, "species": [classes[c] for c in y], "hard": every_wrong})
    hard = hard.groupby(["label", "species"]).agg(photos=("hard", "size"), always_wrong=("hard", "sum"))
    hard["always_wrong_share"] = hard.always_wrong / hard.photos * 100
    hard.sort_values("always_wrong_share", ascending=False).to_csv(args.out / "hard.csv")

    pd.set_option("display.width", 220)
    cols = ["base_errors", "fixed_synthetic_only", "fixed_augmented_only", "fixed_both", "fixed_neither",
            "broken_synthetic", "broken_augmented", "fixed_by_other_seed", "broken_by_other_seed",
            "oracle_base_other_seed", "oracle_base_synthetic", "oracle_base_augmented"]
    print("Errors of each base and who fixes them (photos, mean over seeds):")
    print(three_mean[cols].round(1).to_string())
    print("\nShare of errors inside the right genus (%):")
    print(gen.round(1).to_string())
    print(f"\nPhotos wrong in every scenario and seed: {every_wrong.sum()} of {len(y)} "
          f"({every_wrong.mean() * 100:.1f}%)")


if __name__ == "__main__":
    main()
