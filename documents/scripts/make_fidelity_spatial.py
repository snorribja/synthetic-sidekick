"""Spatial view of fidelity: where real, DataDream and augmented images sit around a species' centre.

Each image is drawn at its exact cosine distance (in CLIP ViT-B/16 features) from the centre of the
species' 16 real training photos; only the angle is a projection (the species' first two principal
components). The dashed ring is the mean distance of new real photos (validation), so the fidelity
ratio of a set is its mean radius over that ring. Right: the ratio for every species.

Needs the cached features of synthetic_quality.py (outputs/quality/frozen_*.pt).
Run from the repo root: python documents/scripts/make_fidelity_spatial.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

INK, SYN, AUG, MUTED = "#111111", "#e4002b", "#8a8a8a", "#c8c8c8"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

ROOT = Path(__file__).resolve().parents[2]
FEATS = sorted((ROOT / "outputs" / "quality").glob("frozen_*.pt"))[-1]
TABLE = ROOT / "results_archive" / "modal" / "run4" / "quality" / "synthetic_quality.csv"
OUT = ROOT / "documents" / "figures" / "fidelity_spatial"
EXAMPLES = ["Russula recondita", "Mycena haematopus", "Mycena leptocephala"]  # lowest, middle, highest ratio
PER_SET = 60  # points drawn per set, for legibility

d = torch.load(FEATS, weights_only=False)
f, classes = d["features"], d["classes"]
q = pd.read_csv(TABLE)
rng = np.random.default_rng(0)


def polar_points(x, centroid, basis):
    """Radius = exact cosine distance to the centre; angle from the species' 2-D projection."""
    r = (1 - x @ centroid).numpy()
    p = ((x - centroid) @ basis).numpy()
    a = np.arctan2(p[:, 1], p[:, 0])
    return r * np.cos(a), r * np.sin(a)


fig = plt.figure(figsize=(11, 3.6))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.15], wspace=0.35)
sets = [("val", "real (new)", INK, "o"), ("synthetic", "DataDream", SYN, "o"), ("augmented", "augmented", AUG, "o")]
lim = 0
axes = []
for i, sp in enumerate(EXAMPLES):
    c = classes.index(sp)
    train = f["train"][0][f["train"][1] == c]
    centroid = F.normalize(train.mean(0), dim=0)
    pool = {k: f[k][0][f[k][1] == c] for k, *_ in sets}
    allx = torch.cat([train, *pool.values()]) - centroid
    basis = torch.linalg.svd(allx, full_matrices=False).Vh[:2].T
    ax = fig.add_subplot(gs[i])
    axes.append(ax)
    for k, label, color, m in sets:
        x = pool[k]
        x = x[rng.choice(len(x), min(PER_SET, len(x)), replace=False)]
        px, py = polar_points(x, centroid, basis)
        ax.scatter(px, py, s=11, c=color, alpha=0.55 if k != "val" else 0.8, lw=0, label=label, zorder=3 if k == "synthetic" else 2)
        lim = max(lim, np.abs(np.r_[px, py]).max())
    ref = (1 - pool["val"] @ centroid).mean().item()
    ax.add_patch(plt.Circle((0, 0), ref, fill=False, ls="--", lw=0.9, color=INK, zorder=4))
    ax.plot(0, 0, marker="+", ms=9, mew=1.6, color=INK, zorder=5)
    row = q[q.species == sp].iloc[0]
    ax.set_title(f"{sp}\nDataDream {row.fidelity_ratio_synthetic:.2f} · augmented {row.fidelity_ratio_augmented:.2f}",
                 fontsize=8.5)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
for ax in axes:
    ax.set_xlim(-lim * 1.05, lim * 1.05); ax.set_ylim(-lim * 1.05, lim * 1.05)
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], ls="", marker="o", ms=5, color=c, label=l) for _, l, c, _ in sets] + [
    Line2D([], [], ls="", marker="+", ms=8, mew=1.6, color=INK, label="species centre (its 16 training photos)"),
    Line2D([], [], ls="--", lw=0.9, color=INK, label="mean distance of a new real photo")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=7.5,
           handletextpad=0.3, columnspacing=1.2)

# Right: ratio of every species, one dot each.
ax = fig.add_subplot(gs[3])
for j, (col, label, color) in enumerate([("fidelity_ratio_synthetic", "DataDream", SYN),
                                         ("fidelity_ratio_augmented", "augmented", AUG)]):
    v = q[col].to_numpy()
    ax.scatter(v, j + rng.uniform(-0.12, 0.12, len(v)), s=14, c=color, alpha=0.75, lw=0)
    ax.plot([v.mean()] * 2, [j - 0.25, j + 0.25], color=INK, lw=1.6)
    ax.text(v.mean() + 0.03, j + 0.3, f"mean {v.mean():.2f} (range {v.min():.2f}–{v.max():.2f})", ha="left", va="bottom",
            fontsize=7.5)
ax.axvline(1, ls="--", lw=0.9, color=INK)
ax.set_yticks([0, 1], ["DataDream", "augmented"])
ax.set_ylim(-0.5, 1.7)
ax.set_xlabel("Fidelity ratio (1 = like a new real photo)")
ax.set_title("All 30 species", fontsize=8.5)

fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
print("wrote", OUT.with_suffix(".png"))
