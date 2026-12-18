"""Two figures on why the DataDream images transfer poorly, from frozen CLIP ViT-B/16 features.

  species_similarity   how similar each pair of species is, measured on held-out real photos and on
                       DataDream images (30 x 30 heatmaps, species sorted by genus), and the pair
                       similarities of DataDream and augmented images against real ones (Spearman rho).
  separability         a linear probe trained on half of an image set, tested on the other half
                       ("same kind") and on the real test photos ("real"). Separable but not
                       transferable = high on the first, low on the second.

Features: synthetic_quality.py's cache (outputs/quality/frozen_*.pt; on Modal: ss-data cache/quality).
Similarities: each set's features minus that set's mean feature (removes the shared offset, such as
DataDream's "synthetic style", which otherwise makes every pair look ~0.97 similar), then cosine
between species centroids. Probe: multinomial logistic regression on standardised features, C chosen
per training set on the real validation photos. Augmented images are split by source photo, so the
held-out half never contains edits of a training photo; DataDream images are split at random.

    python documents/scripts/make_similarity_figures.py
      -> documents/figures/species_similarity.{png,pdf}, documents/figures/separability.{png,pdf},
         results_archive/cpu/similarity/*.csv
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
FIG, OUT = ROOT / "documents/figures", ROOT / "results_archive/cpu/similarity"
OUT.mkdir(parents=True, exist_ok=True)
INK, SYN, AUG, MUTED = "#111111", "#e4002b", "#8a8a8a", "#c8c8c8"  # as pipelines/analysis/make_figures.py
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.bbox": "tight",
                     "font.family": "sans-serif"})
SPLITS, CS = 5, [0.01, 0.1, 1.0, 10.0]

cache = sorted((ROOT / "outputs/quality").glob("frozen_*.pt"))[-1]
data = torch.load(cache, weights_only=False)
classes, feats, paths = data["classes"], data["features"], data["paths"]
K = len(classes)
genus = [c.split()[0] for c in classes]


def centroid_sims(x, y):
    """Cosine similarity between species centroids, after removing the set's mean feature."""
    x = x - x.mean(0)
    c = F.normalize(torch.stack([x[y == k].mean(0) for k in range(K)]), dim=1)
    return (c @ c.T).numpy()


real_x = torch.cat([feats["val"][0], feats["test"][0]])
real_y = torch.cat([feats["val"][1], feats["test"][1]])
sims = {"real (held-out)": centroid_sims(real_x, real_y), "real (training)": centroid_sims(*feats["train"]),
        "DataDream": centroid_sims(*feats["synthetic"]), "augmented": centroid_sims(*feats["augmented"])}
iu = np.triu_indices(K, 1)
pairs = {k: v[iu] for k, v in sims.items()}
rho = {k: spearmanr(pairs[k], pairs["real (held-out)"]).statistic for k in ("real (training)", "DataDream", "augmented")}
same_genus = np.array([genus[i] == genus[j] for i, j in zip(*iu)])
pd.DataFrame({"species_a": [classes[i] for i in iu[0]], "species_b": [classes[j] for j in iu[1]],
              "same_genus": same_genus, **{f"sim_{k}": v for k, v in pairs.items()}}
             ).to_csv(OUT / "pair_similarity.csv", index=False)
pd.Series(rho, name="spearman_vs_real_heldout").to_csv(OUT / "similarity_rho.csv")
print("Spearman with held-out real pair similarities:", {k: round(v, 3) for k, v in rho.items()})
# genus contrast: mean similarity of same-genus pairs minus that of different-genus pairs
contrast = pd.DataFrame({k: {"same_genus": v[same_genus].mean(), "different_genus": v[~same_genus].mean()}
                         for k, v in pairs.items()}).T
contrast["within_minus_between"] = contrast["same_genus"] - contrast["different_genus"]
contrast.to_csv(OUT / "genus_contrast.csv")
print(contrast.round(3))

# ---------------------------------------------------------------- figure 1: species similarity
fig = plt.figure(figsize=(13.5, 5.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], height_ratios=[1, 0.035], wspace=0.22, hspace=0.62)
short = [f"{c.split()[0][0]}. {c.split()[1]}" for c in classes]  # e.g. M. galopus
lim = max(np.abs(sims[k][iu]).max() for k in ("real (held-out)", "DataDream"))
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
bounds = [i for i in range(1, K) if genus[i] != genus[i - 1]]
for col, (key, title) in enumerate((("real (held-out)", "Real photos (held out)"),
                                    ("DataDream", "Synthetic images"))):
    ax = fig.add_subplot(gs[0, col])
    m = sims[key].copy()
    np.fill_diagonal(m, np.nan)
    im = ax.imshow(m, cmap="RdBu_r", norm=norm, interpolation="nearest")
    for b in bounds:
        ax.axhline(b - 0.5, color="white", lw=1.4)
        ax.axvline(b - 0.5, color="white", lw=1.4)
    ax.set_xticks(range(K), short, rotation=90, fontsize=6.5, style="italic")
    ax.set_yticks(range(K), short if col == 0 else [""] * K, fontsize=6.5, style="italic")
    ax.tick_params(length=0, pad=1.5)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title)
cax = fig.add_subplot(gs[1, 0:2])
fig.colorbar(im, cax=cax, orientation="horizontal").set_label(
    "Similarity between two species (cosine of centred species means; diagonal left blank)", fontsize=8)

ax = fig.add_subplot(gs[:, 2])
z = {k: (v - v.mean()) / v.std() for k, v in pairs.items()}
ax.axline((0, 0), slope=1, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
ax.scatter(z["real (held-out)"], z["augmented"], s=9, color=AUG, alpha=0.6, lw=0,
           label=f"augmented  ρ = {rho['augmented']:.2f}")
ax.scatter(z["real (held-out)"], z["DataDream"], s=9, color=SYN, alpha=0.75, lw=0,
           label=f"synthetic  ρ = {rho['DataDream']:.2f}")
ax.set_xlabel("Similarity of the pair in real photos (z-score)")
ax.set_ylabel("Similarity of the same pair in\nsynthetic or augmented images (z-score)")
ax.set_title("Same pairs, compared")
ax.legend(frameon=False, loc="upper left", fontsize=8, handletextpad=0.2)
ax.text(0.98, 0.03, f"{len(iu[0])} species pairs\nreal training photos: ρ = {rho['real (training)']:.2f}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#555555")
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"species_similarity.{ext}", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: separability
def source_photo(p):  # augmented file names are <source photo index>_<copy>.jpg
    return int(Path(p).stem.split("_")[0])


def probe(x_tr, y_tr, C):
    scaler = StandardScaler().fit(x_tr)
    clf = LogisticRegression(C=C, max_iter=3000).fit(scaler.transform(x_tr), y_tr)
    return lambda x: clf.predict(scaler.transform(x))


val_x, val_y = (t.numpy() for t in feats["val"])
test_x, test_y = (t.numpy() for t in feats["test"])


def best_C(x, y):
    return max(CS, key=lambda C: (probe(x, y, C)(val_x) == val_y).mean())


rows = []
tr_x, tr_y = (t.numpy() for t in feats["train"])
C = best_C(tr_x, tr_y)
rows.append({"set": "real", "split": 0, "C": C, "same_kind": np.nan,
             "real_test": (probe(tr_x, tr_y, C)(test_x) == test_y).mean() * 100})
for name in ("augmented", "synthetic"):
    x, y = (t.numpy() for t in feats[name])
    if name == "augmented":
        group = np.array([source_photo(p) for p in paths[name]])  # 16 source photos per species
    for s in range(SPLITS):
        rng = np.random.default_rng(s)
        if name == "augmented":  # hold out whole source photos: 8 of the 16 per species
            held = np.zeros(len(y), bool)
            for k in range(K):
                chosen = rng.permutation(16)[:8]
                held |= (y == k) & np.isin(group, chosen)
        else:
            held = np.zeros(len(y), bool)
            for k in range(K):
                idx = np.flatnonzero(y == k)
                held[rng.permutation(idx)[:len(idx) // 2]] = True
        a, b = ~held, held
        C = best_C(x[a], y[a])
        f = probe(x[a], y[a], C)
        rows.append({"set": name, "split": s, "C": C, "same_kind": (f(x[b]) == y[b]).mean() * 100,
                     "real_test": (f(test_x) == test_y).mean() * 100})
sep = pd.DataFrame(rows)
sep.to_csv(OUT / "separability_runs.csv", index=False)
summary = sep.groupby("set", sort=False)[["same_kind", "real_test"]].agg(["mean", "std"])
summary.to_csv(OUT / "separability.csv")
print(summary.round(1))

fig, ax = plt.subplots(figsize=(4.6, 3.3))
real_acc = sep.loc[sep["set"] == "real", "real_test"].iloc[0]
w = 0.36
for i, (name, label, col) in enumerate((("augmented", "Augmented", AUG), ("synthetic", "DataDream", SYN))):
    m = summary.loc[name]
    for j, (metric, fill) in enumerate((("same_kind", False), ("real_test", True))):
        mean, sd = m[(metric, "mean")], m[(metric, "std")]
        xpos = i + (j - 0.5) * w
        ax.bar(xpos, mean, w * 0.92, color=col if fill else "white", edgecolor=col, lw=1.6,
               yerr=sd, error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 0})
        ax.text(xpos, mean + sd + 1.2, f"{mean:.1f}", ha="center", fontsize=8.5)
ax.axhline(real_acc, color=INK, lw=1, ls=(0, (3, 3)))
ax.text(1.62, real_acc + 1, f"trained on the 16 real\nphotos: {real_acc:.1f}", fontsize=7.5, ha="right",
        va="bottom", color=INK)
ax.set_xticks([0, 1], ["Augmented", "DataDream"])
ax.set_xlim(-0.6, 1.65)
ax.set_ylim(0, max(summary[("same_kind", "mean")].max(), real_acc) + 14)
ax.set_ylabel("Test accuracy (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="held-out images of the same kind"),
                   Patch(facecolor=INK, edgecolor=INK, label="real test photos")],
          frameon=False, loc="upper left", fontsize=8)
ax.set_title("Separable, but not transferable")
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"separability.{ext}", dpi=200)
plt.close(fig)
print("wrote", FIG / "species_similarity.png", "and", FIG / "separability.png")
