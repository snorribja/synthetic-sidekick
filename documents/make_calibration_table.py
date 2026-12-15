"""Table: test accuracy and calibration (ECE) for full fine-tuning and the zero-shot helper (Run 2).

    python documents/make_calibration_table.py   ->  documents/calibration_table.tex

Needs \\usepackage{booktabs}. The lowest ECE in each block is in bold. Linear-probe scenarios are
left out of the rows (all well calibrated); their ECE range goes in the caption.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
m = pd.read_csv(ROOT / "results_vm2/final/summary_mean_std.csv").set_index("label")

BLOCKS = [
    ("Full fine-tuning", [
        ("4", "Real only"),
        ("5", "+ synthetic, mixed"),
        ("8", "+ synthetic, helper"),
        ("5A", "+ augmented, mixed"),
        ("8C", "+ augmented, helper"),
        ("5AS", "+ augmented \\& synthetic, mixed"),
        ("8CS", "+ augmented \\& synthetic, helper"),
    ]),
    ("Zero-shot CLIP + helper", [
        ("6", "Helper on real"),
        ("7", "Helper on real + synthetic"),
        ("7A", "Helper on real + augmented"),
    ]),
]
LINEAR = ["1", "2", "2A", "2AS", "3", "3C", "3CS", "3AS"]

tex = [r"\begin{table}[t]", r"\centering", r"\small",
       r"\begin{tabular}{llcc}", r"\toprule",
       r"& Scenario & Accuracy (\%) & ECE $\downarrow$ \\", r"\midrule"]
for i, (title, rows) in enumerate(BLOCKS):
    rows = [(l, t) for l, t in rows if l in m.index]
    if i:
        tex.append(r"\addlinespace")
    tex.append(rf"\multicolumn{{4}}{{l}}{{\textit{{{title}}}}} \\")
    best = min(m.loc[l, "test_ece_mean"] for l, _ in rows)
    for label, text in rows:
        r = m.loc[label]
        ece = f"{r['test_ece_mean']:.3f} $\\pm$ {r['test_ece_std']:.3f}"
        if r["test_ece_mean"] == best:
            ece = f"\\textbf{{{r['test_ece_mean']:.3f}}} $\\pm$ {r['test_ece_std']:.3f}"
        tex.append(f"{label} & {text} & {r['test_accuracy_mean'] * 100:.1f} & {ece} \\\\")

lin = m.loc[[l for l in LINEAR if l in m.index], "test_ece_mean"]
tex += [r"\bottomrule", r"\end{tabular}",
        r"\caption{Test accuracy and expected calibration error (ECE, 15 bins; lower is better), "
        r"mean $\pm$ standard deviation over seeds (10 for full fine-tuning, 5 for the zero-shot helper). "
        r"The lowest ECE in each block is in bold. All linear-probe scenarios are well calibrated "
        rf"(ECE {lin.min():.3f}--{lin.max():.3f}) and are omitted.}}",
        r"\label{tab:calibration}", r"\end{table}", ""]
(ROOT / "documents/calibration_table.tex").write_text("\n".join(tex))
print("\n".join(tex))
