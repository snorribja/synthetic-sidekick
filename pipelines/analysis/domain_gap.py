"""How far the synthetic (and augmented) images are from the real ones, per species: the proxy A-distance.

    python -m pipelines.analysis.domain_gap [--results results] [--out results/domain_gap.csv]

For each image set, a classifier learns to tell its images from real ones, on frozen
CLIP ViT-B/16 image features (the features the final layer and the helpers read). Its
balanced error ε, from 5-fold cross-validation, gives the proxy A-distance of Ben-David
et al. (2010): d_A = 2(1 − 2ε). d_A is 0 when the sets can't be told apart (ε = 0.5) and
2 when they always can (ε = 0). It is computed over all species together and for each
species alone (its real images against its own generated or augmented ones).

Real images: the training and validation images (16 + 20 per species), the 2022 photos
the classifiers learn from; --real-splits changes this. The classifier is logistic
regression with balanced class weights, since there are far more generated images.

If --results holds runs with per-species test accuracy (runs made after this script was
added), the gain from synthetic images per species is joined in (2 − 1, 3 − 1, 5 − 4,
8 − 4, 7 − 6, mean over seeds) with its Spearman correlation with d_A. The conjecture
predicts a negative one: species whose synthetic images are further from the real ones
gain less.

Writes --out (one row per set and species, plus an "all" row per set) and, with
per-species results, <out stem>_correlation.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipelines import common

GAIN_PAIRS = {"2-1": ("2", "1"), "3-1": ("3", "1"), "5-4": ("5", "4"), "8-4": ("8", "4"), "7-6": ("7", "6")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--real-splits", nargs="+", default=["train", "val"], help="Which real split files to use")
    p.add_argument("--sets", nargs="+", default=["synthetic=data/synthetic", "augmented=data/augmented"],
                   help="name=folder for each image set to compare with the real images")
    p.add_argument("--results", type=Path, default=Path("results"), help="Runs with per-species test accuracy")
    p.add_argument("--out", type=Path, default=Path("results/domain_gap.csv"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def proxy_a_distance(x_real, x_other, folds, seed):
    """Balanced cross-validated error of telling the two sets apart, and d_A = 2(1 - 2ε)."""
    x = np.concatenate([x_real, x_other])
    y = np.r_[np.zeros(len(x_real)), np.ones(len(x_other))]
    folds = min(folds, len(x_real), len(x_other))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    pred = cross_val_predict(model, x, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    error = 1 - balanced_accuracy_score(y, pred)
    return error, float(np.clip(2 * (1 - 2 * error), 0, 2))


def per_species_gains(results_dir, n_classes):
    """{pair: array of mean per-species gain}, from result JSONs that have per-species accuracy."""
    per_label = {}
    for path in Path(results_dir).glob("*_seed*.json"):
        r = json.loads(path.read_text())
        if r.get("test_per_class_accuracy"):
            per_label.setdefault(r["label"], {})[r["seed"]] = np.array(r["test_per_class_accuracy"], dtype=float)
    gains = {}
    for pair, (a, b) in GAIN_PAIRS.items():
        seeds = sorted(set(per_label.get(a, {})) & set(per_label.get(b, {})))
        if seeds:  # same seed, same real images: a paired difference per seed, then the mean
            gains[pair] = np.mean([per_label[a][s] - per_label[b][s] for s in seeds], axis=0)
    return gains


def main(argv=None):
    args = parse_args(argv)
    common.seed_everything(args.seed)
    classes = common.load_classes(args.splits)
    model, preprocess = common.load_clip(args.device)
    clf = common.Classifier(model.visual, torch.nn.Identity())
    del model

    def features(dataset):
        x, y = common.extract_features(clf, dataset, args)
        return x.float().cpu().numpy(), y.cpu().numpy()

    reals = [features(common.SplitDataset(args.splits / f"{name}.csv", preprocess)) for name in args.real_splits]
    x_real, y_real = np.concatenate([x for x, _ in reals]), np.concatenate([y for _, y in reals])

    rows = []
    for spec in args.sets:
        name, folder = spec.split("=", 1)
        if not Path(folder).is_dir():
            print(f"Skipping {name}: no {folder}")
            continue
        x_other, y_other = features(common.synthetic_dataset(Path(folder), classes, preprocess))
        error, d_a = proxy_a_distance(x_real, x_other, args.folds, args.seed)
        rows.append({"set": name, "class": "all", "species": "all", "n_real": len(x_real), "n_other": len(x_other),
                     "error": error, "d_A": d_a})
        print(f"{name}: all species, error {error:.3f}, d_A {d_a:.3f}")
        for c, species in enumerate(classes):
            error, d_a = proxy_a_distance(x_real[y_real == c], x_other[y_other == c], args.folds, args.seed)
            rows.append({"set": name, "class": c, "species": species, "n_real": int((y_real == c).sum()),
                         "n_other": int((y_other == c).sum()), "error": error, "d_A": d_a})
    table = pd.DataFrame(rows)

    gains = per_species_gains(args.results, len(classes))
    correlations = []
    for pair, gain in gains.items():
        table.loc[table["class"] != "all", f"gain_{pair}"] = np.tile(gain, table["set"].nunique())
        synth = table[(table["set"] == "synthetic") & (table["class"] != "all")]
        if len(synth):
            rho, p = spearmanr(synth["d_A"], synth[f"gain_{pair}"])
            correlations.append({"pair": pair, "spearman_rho": rho, "p_value": p, "n_species": len(synth)})
            print(f"gain {pair} vs synthetic d_A: Spearman rho {rho:+.3f} (p = {p:.3f})")
    if not gains:
        print(f"No per-species accuracy in {args.results}: rerun the scenarios to join the gains in")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")
    if correlations:
        out = args.out.with_name(args.out.stem + "_correlation.csv")
        pd.DataFrame(correlations).to_csv(out, index=False)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
