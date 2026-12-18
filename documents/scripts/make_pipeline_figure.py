"""Paper figure: the training pipeline as one left-to-right diagram. The shared part (real photos -> CLIP ->
prediction) is drawn once; each way of using the extra images is a line style: dashed = mixed into the
main model's batches, dotted = trains the helper; red = synthetic, grey = augmented.
Same colours as pipelines/analysis/make_figures.py.

    python documents/scripts/make_pipeline_figure.py      # documents/figures/pipeline.{pdf,png}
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
plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02, "mathtext.fontset": "dejavusans"})

W, H = 138, 52  # drawing units; 1 unit = 0.05 in


def box(ax, x0, y0, x1, y1, text, kind, bold=False, size=9):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fc, ec=ec, lw=0.8 if kind == "step" else 1.1, zorder=3))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, zorder=4,
            fontweight="bold" if bold else "normal", color=SYN if kind == "syn" else INK, linespacing=1.2)


def path(ax, pts, colour=INK, ls=SOLID, lw=1.0):
    """Polyline through pts with an arrowhead at the end."""
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=colour, ls=ls, lw=lw, zorder=2, solid_capstyle="butt")
    ax.annotate("", pts[-1], pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=0, mutation_scale=8, shrinkA=0, shrinkB=0))


def note(ax, x, y, text, ha="center", colour=AUG, size=7.5):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=colour, zorder=4)


def main(out=Path("documents/figures")):
    fig = plt.figure(figsize=(W * 0.05, H * 0.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Data: 16 real photos per species, and two extra image sets made once from them
    box(ax, 0.6, 18, 18.6, 26, "Real\n16 / species", "real", bold=True, size=8.5)
    box(ax, 21, 42, 39, 50, "DataDream\nSD 2.1 + LoRA", "step", size=8)
    box(ax, 41.5, 42, 60.5, 50, "Synthetic\n200 / species", "syn", bold=True, size=8)
    box(ax, 21, 2, 39, 10, "TrivialAugment", "step", size=8)
    box(ax, 41.5, 2, 60.5, 10, "Augmented\n200 / species", "aug", bold=True, size=8)
    path(ax, [(9, 26), (9, 46), (21, 46)])
    path(ax, [(9, 18), (9, 6), (21, 6)])
    path(ax, [(39, 46), (41.5, 46)])
    path(ax, [(39, 6), (41.5, 6)])

    # Shared part: main model and the blend that makes the prediction
    box(ax, 72, 16, 88, 28, "CLIP\nViT-B/16", "model", bold=True)
    box(ax, 103, 31, 123, 38, "MLP helper", "model", bold=True)
    box(ax, 97, 18, 129, 26, r"$(1-w)\,p_{\mathrm{main}} + w\,p_{\mathrm{helper}}$", "out", size=9)
    path(ax, [(18.6, 22), (72, 22)])                                  # real photos, every scenario
    path(ax, [(88, 22), (97, 22)])
    note(ax, 92.5, 24, r"$p_{\mathrm{main}}$", colour=INK, size=8)
    path(ax, [(113, 31), (113, 26)])
    note(ax, 114, 28.5, r"$p_{\mathrm{helper}}$", ha="left", colour=INK, size=8)
    path(ax, [(80, 28), (80, 35.5), (103, 35.5)], INK, DASHED, lw=0.6)  # frozen features for the helper
    note(ax, 91.5, 37.3, "frozen features")
    note(ax, 129, 14.2, "prediction; w on validation, 0 if no helper", ha="right")

    # The four ways to use the extra images
    path(ax, [(51, 42), (51, 25), (72, 25)], SYN, DASHED)            # mixed into training
    path(ax, [(51, 10), (51, 19), (72, 19)], AUG, DASHED)
    path(ax, [(60.5, 46), (113, 46), (113, 38)], SYN, DOTTED, lw=1.2)  # helper
    path(ax, [(60.5, 6), (134, 6), (134, 34.5), (123, 34.5)], AUG, DOTTED, lw=1.2)
    # real photos into the helper (zero-shot 6, 7, 7A): branch off the real line
    path(ax, [(64, 22), (64, 33), (103, 33)], INK, DOTTED, lw=1.2)
    ax.plot(64, 22, "o", ms=2.6, color=INK, zorder=3)

    handles = [Line2D([], [], color=INK, ls=SOLID, lw=1.0, label="real photos, main model"),
               Line2D([], [], color=SYN, ls=DASHED, lw=1.0, label="synthetic, mixed in (2, 5)"),
               Line2D([], [], color=AUG, ls=DASHED, lw=1.0, label="augmented, mixed in (2A, 5A)"),
               Line2D([], [], color=INK, ls=DOTTED, lw=1.2, label="real photos, helper (6, 7, 7A)"),
               Line2D([], [], color=SYN, ls=DOTTED, lw=1.2, label="synthetic, helper (3, 8, 7)"),
               Line2D([], [], color=AUG, ls=DOTTED, lw=1.2, label="augmented, helper (3C, 8C, 7A)"),
               Line2D([], [], color=INK, ls=DASHED, lw=0.6, label="frozen CLIP features")]
    ax.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.01), frameon=False,
              fontsize=8, handlelength=2.4, columnspacing=1.6, handletextpad=0.5, borderaxespad=0,
              labelspacing=0.3)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"pipeline.{ext}", dpi=300)
    print(f"wrote {out}/pipeline.pdf and .png")


if __name__ == "__main__":
    main()
