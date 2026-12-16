"""Paper figure: the training pipeline as one left-to-right diagram. The shared part (real photos -> CLIP ->
prediction) is drawn once; each way of using the extra images is a line style: dashed = mixed into the
main model's batches, dotted = trains the helper; red = synthetic, grey = augmented.
Same colours as pipelines/make_figures.py.

    python documents/make_pipeline_figure.py      # documents/figures/pipeline.{pdf,png}
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

INK, SYN, AUG, MUTED = "#111111", "#e4002b", "#8a8a8a", "#c8c8c8"
FILL = {"real": ("white", INK), "syn": ("#fde6eb", SYN), "aug": ("#f0f0f0", AUG),
        "model": ("#e9e9e9", INK), "step": ("white", MUTED), "out": ("white", INK)}
SOLID, DASHED, DOTTED = "-", (0, (4, 2)), (0, (1, 1.6))
plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "savefig.bbox": "tight",
                     "mathtext.fontset": "dejavusans"})

W, H = 140, 63  # drawing units; 1 unit = 0.05 in


def box(ax, x0, y0, x1, y1, text, kind, bold=False, size=7):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.8 if kind == "step" else 1.1, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, zorder=4,
            fontweight="bold" if bold else "normal", color=SYN if kind == "syn" else INK, linespacing=1.25)


def path(ax, pts, colour=INK, ls=SOLID, lw=1.0):
    """Polyline through pts with an arrowhead at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=colour, ls=ls, lw=lw, zorder=2, solid_capstyle="butt")
    ax.annotate("", pts[-1], pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0, mutation_scale=7, shrinkA=0, shrinkB=0))


def note(ax, x, y, text, ha="center", colour=AUG, size=6):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=colour, zorder=4)


def main(out=Path("documents/figures")):
    fig = plt.figure(figsize=(W * 0.05, H * 0.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Data: 16 real photos per species, and two extra image sets made once from them
    box(ax, 2, 26, 16, 34, "Real\n16 / species", "real", bold=True)
    box(ax, 21, 52, 37, 60, "DataDream\nSD 2.1 + LoRA", "step", size=6.5)
    box(ax, 42, 52, 58, 60, "Synthetic\n200 / species", "syn", bold=True, size=6.5)
    box(ax, 21, 11, 37, 19, "TrivialAugment", "step", size=6.5)
    box(ax, 42, 11, 58, 19, "Augmented\n200 / species", "aug", bold=True, size=6.5)
    path(ax, [(9, 34), (9, 56), (21, 56)])
    path(ax, [(9, 26), (9, 15), (21, 15)])
    path(ax, [(37, 56), (42, 56)])
    path(ax, [(37, 15), (42, 15)])

    # Shared part: main model and the blend that makes the prediction
    box(ax, 72, 24, 88, 36, "CLIP\nViT-B/16", "model", bold=True)
    box(ax, 104, 40, 122, 48, "MLP helper", "model", bold=True, size=6.5)
    box(ax, 99, 26, 127, 34, r"$(1-w)\,p_{\mathrm{main}} + w\,p_{\mathrm{helper}}$", "out", size=6.8)
    path(ax, [(16, 30), (72, 30)])                                  # real photos, every scenario
    path(ax, [(88, 30), (99, 30)])
    note(ax, 93.5, 32, r"$p_{\mathrm{main}}$", colour=INK, size=6)
    path(ax, [(113, 40), (113, 34)])
    note(ax, 114, 37, r"$p_{\mathrm{helper}}$", ha="left", colour=INK, size=6)
    path(ax, [(80, 36), (80, 44), (104, 44)], INK, DASHED, lw=0.6)  # frozen features for the helper
    note(ax, 92, 45.8, "frozen features")
    note(ax, 113, 22.5, "prediction; w on validation, 0 if no helper")

    # The four ways to use the extra images
    path(ax, [(50, 52), (50, 33), (72, 33)], SYN, DASHED)            # mixed into training
    path(ax, [(50, 19), (50, 27), (72, 27)], AUG, DASHED)
    path(ax, [(58, 56), (113, 56), (113, 48)], SYN, DOTTED, lw=1.2)  # helper
    path(ax, [(58, 15), (135, 15), (135, 44), (122, 44)], AUG, DOTTED, lw=1.2)

    handles = [Line2D([], [], color=INK, ls=SOLID, lw=1.0, label="real photos (every scenario)"),
               Line2D([], [], color=INK, ls=DASHED, lw=0.6, label="frozen CLIP features"),
               Line2D([], [], color=SYN, ls=DASHED, lw=1.0, label="synthetic, mixed in (2, 5)"),
               Line2D([], [], color=SYN, ls=DOTTED, lw=1.2, label="synthetic, helper (3, 8)"),
               Line2D([], [], color=AUG, ls=DASHED, lw=1.0, label="augmented, mixed in (2A, 5A)"),
               Line2D([], [], color=AUG, ls=DOTTED, lw=1.2, label="augmented, helper (3C, 8C)")]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0), frameon=False,
              fontsize=6.3, handlelength=3.2, columnspacing=2.2, borderaxespad=0.2)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"pipeline.{ext}", dpi=300)
    print(f"wrote {out}/pipeline.pdf and .png")


if __name__ == "__main__":
    main()
