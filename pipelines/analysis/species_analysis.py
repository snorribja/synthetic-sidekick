"""Which species gain from synthetic (or augmented) images, and what predicts it.

    python -m pipelines.analysis.species_analysis --results results_archive/run2_vm/final

For each species, from per_species.csv (test accuracy, mean over seeds) and domain_gap.csv:
the gain of each scenario pair (e.g. 8 - 4) and five properties of the species:
zero-shot accuracy (0), real-only accuracy (1), synthetic-only accuracy (S), number of test
images, and the proxy A-distance between its real and synthetic images. Writes

- species_analysis.csv: one row per species, the properties and every gain;
- species_analysis_correlation.csv: Spearman rho and p between each property and each gain,
  plus the partial rho of synthetic-only accuracy given real-only accuracy (so "easy species
  gain more" is ruled out).

Caveat: the properties and the gains are measured on the same test images, so per-species
test noise is shared; and S and the synthetic helper learn from the same images. Use the
validation set to act on this (e.g. gate the helper per species).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr

PAIRS = {"2-1": ("2", "1"), "3-1": ("3", "1"), "5-4": ("5", "4"), "8-4": ("8", "4"), "7-6": ("7", "6"),
         "2A-1": ("2A", "1"), "3C-1": ("3C", "1"), "5A-4": ("5A", "4"), "8C-4": ("8C", "4")}


def partial_spearman(x, y, given):
    """Spearman correlation of x and y after removing the rank-linear effect of `given`."""
    rx, ry, rz = (rankdata(v) for v in (x, y, given))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return pearsonr(ex, ey)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results/final"))
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    args = p.parse_args()

    acc = pd.read_csv(args.results / "per_species.csv").pivot_table(index="class", columns="label", values="mean") * 100
    names = pd.read_csv(args.splits / "classes.csv").set_index("label")["name"]
    n_test = pd.read_csv(args.splits / "test.csv").groupby("label").size()
    table = pd.DataFrame({"species": names, "zeroshot": acc["0"], "real_only": acc["1"],
                          "synthetic_only": acc["S"], "n_test": n_test})
    gap_file = args.results / "domain_gap.csv"
    if gap_file.exists():
        gap = pd.read_csv(gap_file)
        gap = gap[(gap["set"] == "synthetic") & (gap["class"] != "all")]
        table["d_A"] = gap.assign(c=gap["class"].astype(int)).set_index("c")["d_A"]
    properties = [c for c in table.columns if c != "species"]

    pairs = {k: v for k, v in PAIRS.items() if v[0] in acc and v[1] in acc}
    for name, (a, b) in pairs.items():
        table[f"gain_{name}"] = acc[a] - acc[b]
    table.round(3).to_csv(args.results / "species_analysis.csv", index_label="class")

    rows = []
    for name in pairs:
        gain = table[f"gain_{name}"]
        for prop in properties:
            rho, pv = spearmanr(table[prop], gain)
            rows.append({"pair": name, "property": prop, "rho": rho, "p": pv})
        rho, pv = partial_spearman(table["synthetic_only"], gain, table["real_only"])
        rows.append({"pair": name, "property": "synthetic_only given real_only", "rho": rho, "p": pv})
    corr = pd.DataFrame(rows)
    corr.round(4).to_csv(args.results / "species_analysis_correlation.csv", index=False)

    print(f"Wrote {args.results / 'species_analysis.csv'} and species_analysis_correlation.csv\n")
    print("Spearman rho between each species property and its gain (* p < 0.05):")
    shown = corr.assign(cell=[f"{r:+.2f}{'*' if pv < 0.05 else ' '}" for r, pv in zip(corr["rho"], corr["p"])])
    print(shown.pivot(index="property", columns="pair", values="cell").to_string())


if __name__ == "__main__":
    main()
