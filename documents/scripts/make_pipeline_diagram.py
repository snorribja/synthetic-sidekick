"""Simplified pipeline diagram: the three image sets, the three ways to train, and which scenario is which.
Only the scenarios in scenario_comparison.png (1-8, 0, and the controls 2A, 3C, 5A, 8C, 7A); same colours.

    python documents/scripts/make_pipeline_diagram.py   ->  documents/figures/pipeline_diagram.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, LINE = "#191919", "#666666", "#bdbdbd"
GRAY, SYN, AUG, MODEL = "#8a8a8a", "#257de0", "#f47230", "#555555"
FILL = {GRAY: "#f1f1f1", SYN: "#e4effc", AUG: "#fdece2", MODEL: "#f7f7f7", "white": "white"}
DASHED = (0, (3, 2))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
                     "mathtext.fontset": "dejavusans"})

W, H = 200, 128   # drawing units; 1 unit = 0.045 in


def box(ax, x0, y0, x1, y1, text, colour=MODEL, bold=False, size=8, fill=None, lw=1.2, tc=None):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=fill or FILL[colour], ec=colour, lw=lw, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, zorder=4,
            fontweight="bold" if bold else "normal", color=tc or INK, linespacing=1.3)


def arrow(ax, pts, colour=INK, ls="-", lw=1.0):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=colour, ls=ls, lw=lw, zorder=2)
    ax.annotate("", pts[-1], pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0, mutation_scale=8, shrinkA=0, shrinkB=0))


def chip(ax, x, y, label, colour, text, hollow=False):
    """Scenario label in a coloured pill, then a word; returns the x where the next chip can start."""
    w = 3 + 2.2 * len(label)
    ax.add_patch(FancyBboxPatch((x, y - 2.6), w, 5.2, boxstyle="round,pad=0,rounding_size=2.4",
                                fc="white" if hollow else colour, ec=colour, lw=1.3, zorder=3))
    ax.text(x + w / 2, y, label, ha="center", va="center", fontsize=7.5, fontweight="bold", zorder=4,
            color=colour if hollow else "white")
    t = ax.text(x + w + 1.2, y, text, ha="left", va="center", fontsize=7.5, color=INK, zorder=4)
    bb = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transData.inverted())
    return bb.x1 + 3.5


def main():
    fig = plt.figure(figsize=(W * 0.045, H * 0.045))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # --- the three image sets ---------------------------------------------------------------------------
    box(ax, 82, 112, 118, 124, "Real photos\n16 / species", GRAY, bold=True)
    box(ax, 20, 112, 56, 124, "Synthetic\n200 / species", SYN, bold=True, tc=SYN)
    box(ax, 144, 112, 180, 124, "Augmented\n200 / species", AUG, bold=True, tc=AUG)
    arrow(ax, [(82, 118), (56, 118)], SYN)
    ax.text(69, 120.5, "DataDream", ha="center", fontsize=7.5, color=SYN, fontweight="bold")
    ax.text(69, 115.5, "SD 2.1 + LoRA", ha="center", va="top", fontsize=6.8, color=MUTED)
    arrow(ax, [(118, 118), (144, 118)], AUG)
    ax.text(131, 120.5, "TrivialAugment", ha="center", fontsize=7.5, color=AUG, fontweight="bold")
    ax.text(131, 115.5, "control", ha="center", va="top", fontsize=6.8, color=MUTED)
    ax.text(100, 106.5, "FungiTastic-Mini, 30 species  ·  every scenario uses the real photos, "
            "plus at most one extra set", ha="center", va="center", fontsize=7.5, color=MUTED)

    # --- three ways to train (columns) -----------------------------------------------------------------
    cols = [(34, 88), (90, 144), (146, 200)]
    titles = ["Real only", "Mixed into training", "Separate helper"]
    for (x0, x1), t in zip(cols, titles):
        ax.add_patch(FancyBboxPatch((x0, 51), x1 - x0 - 2, 50, boxstyle="round,pad=0,rounding_size=2",
                                    fc="white", ec=LINE, lw=1, zorder=1))
        ax.text(x0 + 3, 96.5, t, ha="left", va="center", fontsize=9.5, fontweight="bold")

    # 1. real only
    x = cols[0][0]
    box(ax, x + 3, 74, x + 15, 82, "real", GRAY)
    box(ax, x + 20, 74, x + 34, 82, "CLIP", MODEL, bold=True)
    box(ax, x + 39, 74, x + 50, 82, "predict", "white", size=7.5, fill="white", lw=1)
    arrow(ax, [(x + 15, 78), (x + 20, 78)])
    arrow(ax, [(x + 34, 78), (x + 39, 78)])
    ax.text(x + 3, 59, "Each step: 32 real photos.\nThe baseline for its row.",
            ha="left", va="center", fontsize=7.3, color=MUTED, linespacing=1.4)

    # 2. mixed
    x = cols[1][0]
    box(ax, x + 3, 80, x + 15, 88, "real", GRAY)
    box(ax, x + 3, 67, x + 15, 75, "", SYN, fill=FILL[SYN])
    ax.text(x + 9, 72.6, "synth.", ha="center", va="center", fontsize=7, color=SYN, zorder=4)
    ax.text(x + 9, 69.2, "or aug.", ha="center", va="center", fontsize=7, color=AUG, zorder=4)
    box(ax, x + 20, 73, x + 34, 82, "CLIP", MODEL, bold=True)
    box(ax, x + 39, 73.5, x + 50, 81.5, "predict", "white", size=7.5, fill="white", lw=1)
    arrow(ax, [(x + 15, 84), (x + 17.5, 84), (x + 17.5, 79.5), (x + 20, 79.5)])
    arrow(ax, [(x + 15, 71), (x + 17.5, 71), (x + 17.5, 75.5), (x + 20, 75.5)], SYN)
    arrow(ax, [(x + 34, 77.5), (x + 39, 77.5)])
    ax.text(x + 3, 59, "Each step: 32 real + 32 extra\nin one batch, one model.",
            ha="left", va="center", fontsize=7.3, color=MUTED, linespacing=1.4)

    # 3. helper
    x = cols[2][0]
    box(ax, x + 3, 81, x + 15, 89, "real", GRAY)
    box(ax, x + 19, 81, x + 31, 89, "CLIP", MODEL, bold=True)
    box(ax, x + 3, 64, x + 15, 72, "", SYN, fill=FILL[SYN])
    ax.text(x + 9, 69.6, "synth.", ha="center", va="center", fontsize=7, color=SYN, zorder=4)
    ax.text(x + 9, 66.2, "or aug.", ha="center", va="center", fontsize=7, color=AUG, zorder=4)
    box(ax, x + 19, 64, x + 31, 72, "MLP\nhelper", MODEL, bold=True, size=7.3)
    box(ax, x + 36, 72.5, x + 51, 80.5, "blend", "white", fill="white", lw=1, bold=True, size=7.5)
    arrow(ax, [(x + 15, 85), (x + 19, 85)])
    arrow(ax, [(x + 15, 68), (x + 19, 68)], SYN)
    arrow(ax, [(x + 25, 81), (x + 25, 72)], MUTED, DASHED, lw=0.8)
    ax.text(x + 26, 76.5, "frozen\nfeatures", ha="left", va="center", fontsize=6, color=MUTED, linespacing=1.1)
    arrow(ax, [(x + 31, 85), (x + 43.5, 85), (x + 43.5, 80.5)])
    arrow(ax, [(x + 31, 68), (x + 43.5, 68), (x + 43.5, 72.5)], SYN)
    ax.text(x + 3, 57, "Main model on real, then helper\non the extra set. Prediction:\n"
            r"$(1-w)\,p_{\rm main} + w\,p_{\rm helper}$, w on val.",
            ha="left", va="center", fontsize=7.3, color=MUTED, linespacing=1.4)

    # --- scenario grid ----------------------------------------------------------------------------------
    rows = [
        ("Linear probing", "frozen CLIP, head trains", [
            [("1", GRAY, "real", False)],
            [("2", SYN, "synthetic", False), ("2A", AUG, "augmented", False)],
            [("3", SYN, "synthetic", True), ("3C", AUG, "augmented", True)]]),
        ("Full fine-tuning", "all of CLIP trains", [
            [("4", GRAY, "real", False)],
            [("5", SYN, "synthetic", False), ("5A", AUG, "augmented", False)],
            [("8", SYN, "synthetic", True), ("8C", AUG, "augmented", True)]]),
        ("Zero-shot CLIP", "no training of CLIP", [
            [("0", GRAY, "no training", False)],
            [],
            [("6", GRAY, "real", True), ("7", SYN, "+ synth.", True), ("7A", AUG, "+ aug.", True)]]),
    ]
    for r, (name, sub, cells) in enumerate(rows):
        y = 37 - 11 * r
        if r:
            ax.plot([2, 198], [y + 5.5, y + 5.5], color="#e6e6e6", lw=0.8, zorder=0)
        ax.text(2, y + 1.6, name, ha="left", va="center", fontsize=8.5, fontweight="bold")
        ax.text(2, y - 2.4, sub, ha="left", va="center", fontsize=6.8, color=MUTED)
        for (x0, _), chips in zip(cols, cells):
            cx = x0 + 3
            if not chips:
                ax.text(cx, y, "—", ha="left", va="center", fontsize=8, color=MUTED)
            for label, colour, text, hollow in chips:
                cx = chip(ax, cx, y, label, colour, text, hollow)
    ax.text(2, 46, "Scenarios", ha="left", va="center", fontsize=9.5, fontweight="bold")

    # --- evaluation -------------------------------------------------------------------------------------
    ax.text(100, 5, "All scored on the 2023 test photos: accuracy and macro F1, mean ± std over seeds "
            "(5; 10 for fine-tuning)", ha="center", va="center", fontsize=7.5, color=INK)

    out = ROOT / "documents/figures/pipeline_diagram.png"
    fig.savefig(out, dpi=250)
    print(out)


if __name__ == "__main__":
    main()
