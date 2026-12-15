"""Figure: test accuracy or macro F1 of each scenario against its real-only baseline and controls (Run 2).

    python documents/make_scenario_figure.py      ->  documents/scenario_comparison.png     (accuracy)
    python documents/make_scenario_figure.py f1   ->  documents/scenario_comparison_f1.png  (macro F1)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "results_vm2/final/summary_mean_std.csv").set_index("label")

F1 = sys.argv[1:] == ["f1"]
METRIC = "test_macro_f1" if F1 else "test_accuracy"
AXIS_LABEL = "Test macro F1 (×100)" if F1 else "Test accuracy (%)"
SUFFIX = "_f1" if F1 else ""

GRAY, SYN, AUG, BOTH = "#8a8a8a", "#257de0", "#f47230", "#00b894"
TEXT, MUTED = "#191919", "#666666"

# (label, row text, colour, mixed=True / helper=False)
PANELS = [
    ("Final layer (frozen CLIP)", [
        ("1", "Real only", GRAY, True),
        ("2", "+ synthetic, mixed", SYN, True),
        ("2A", "+ augmented, mixed", AUG, True),
        ("2AS", "+ augmented & synthetic, mixed", BOTH, True),
        ("3", "+ synthetic, helper", SYN, False),
        ("3C", "+ augmented, helper", AUG, False),
        ("3CS", "+ augmented & synthetic, helper", BOTH, False),
        ("3AS", "+ aug. mixed, synthetic helper", BOTH, False),
    ]),
    ("Full fine-tuning", [
        ("4", "Real only", GRAY, True),
        ("5", "+ synthetic, mixed", SYN, True),
        ("5A", "+ augmented, mixed", AUG, True),
        ("5AS", "+ augmented & synthetic, mixed", BOTH, True),
        ("8", "+ synthetic, helper", SYN, False),
        ("8C", "+ augmented, helper", AUG, False),
        ("8CS", "+ augmented & synthetic, helper", BOTH, False),
    ]),
    ("Zero-shot CLIP + helper", [
        ("6", "Helper on real only", GRAY, False),
        ("7", "Helper on real + synthetic", SYN, False),
        ("7A", "Helper on real + augmented", AUG, False),
    ]),
]
# leave out scenarios that have no results yet
PANELS = [(title, [r for r in rows if r[0] in df.index]) for title, rows in PANELS]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": TEXT})
heights = [len(rows) for _, rows in PANELS]
fig, axes = plt.subplots(len(PANELS), 1, figsize=(7.4, 7.2), sharex=True,
                         gridspec_kw={"height_ratios": heights, "hspace": 0.45})

for ax, (title, rows) in zip(axes, PANELS):
    base = df.loc[rows[0][0], f"{METRIC}_mean"] * 100
    ax.axvline(base, color=GRAY, lw=1, ls=(0, (3, 3)), zorder=1)
    for i, (label, text, colour, mixed) in enumerate(rows):
        y = len(rows) - 1 - i
        m = df.loc[label, f"{METRIC}_mean"] * 100
        s = df.loc[label, f"{METRIC}_std"] * 100
        ax.plot([m - s, m + s], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(m, y, "o", ms=8, zorder=3, mec=colour, mew=2,
                mfc=colour if mixed else "white")
        ax.text(m + s + 0.25, y, f"{m:.1f}", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{t}  ({l})" for l, t, _, _ in reversed(rows)])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=4)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(axis="y", length=0)

axes[-1].set_xlim(*((43.5, 57) if F1 else (47.5, 61)))
axes[-1].set_xlabel(f"{AXIS_LABEL}, mean ± std over seeds")

# legend: colour = extra data, fill = how it is used
from matplotlib.lines import Line2D
handles = [Line2D([], [], marker="o", ls="", ms=7, mfc=c, mec=c, label=l)
           for c, l in [(GRAY, "real only"), (SYN, "+ synthetic"), (AUG, "+ augmented (control)"),
                        (BOTH, "+ both")]]
handles += [Line2D([], [], marker="o", ls="", ms=7, mfc=TEXT, mec=TEXT, label="mixed into training"),
            Line2D([], [], marker="o", ls="", ms=7, mfc="white", mec=TEXT, mew=1.5, label="separate helper")]
fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5,
           bbox_to_anchor=(0.6, 1.0), handletextpad=0.3, columnspacing=1.2)
fig.text(0.99, 0.005, f"Dashed line: real-only baseline of each panel. Zero-shot CLIP alone: {df.loc['0', f'{METRIC}_mean'] * 100:.1f}{'' if F1 else '%'}.",
         ha="right", fontsize=7.5, color=MUTED)
fig.subplots_adjust(top=0.88, left=0.39, right=0.97, bottom=0.08)
out = ROOT / f"documents/scenario_comparison{SUFFIX}.png"
fig.savefig(out, dpi=200)
print(out)
