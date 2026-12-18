"""Why does augmentation beat the DataDream images? Fidelity, diversity and memorization of each
image set, per species, on frozen CLIP ViT-B/16 features, and whether they predict the
per-species gains (species_analysis.csv). Features: GPU, a few minutes, cached; the rest is CPU.

All distances are cosine distances (1 - cos) between normalised CLIP image features.

Fidelity (are the images of the right species?)
  centroid_dist      mean distance of a set's images to the centroid of the species' 16 real
                     training photos; reference: the species' real validation photos (2022, unseen).
  fidelity_ratio     centroid_dist of the set / centroid_dist of the validation photos
                     (1 = as close to the species as a new real photo; > 1 = further).
  wrong_nn           share of a set's images whose nearest real training photo (of all 480) is
                     another species; reference: the validation photos (a 1-NN error rate).
  precision          share of a set's images inside the real-photo manifold of their species
                     (Kynkaanniemi et al. 2019: within the k-NN radius of one of the 16 photos, k=3).
Diversity (do the images vary as much as real ones?)
  pairwise_dist      mean distance between two images of the species in the set;
                     references: the 16 training photos and all held-out photos (val + test).
  recall             share of the species' held-out real photos (val + test) inside the set's
                     manifold (k-NN radius, k=3, on 200 images in both sets, so synthetic vs
                     augmented is a fair comparison).
Memorization (are they copies of the 16 photos DataDream trained on?)
  nn_sim_train       similarity of each image to its nearest training photo of its species.
  memo_gap           nn_sim_train - similarity to the nearest of 16 random validation photos of
                     the species (photos DataDream never saw). About 0 for new real photos (test
                     photos are the reference); > 0 means the set sits closer to the training
                     photos than real photos do, i.e. it copies them.
  near_copy          share with nn_sim_train above the 99th percentile of the same similarity for
                     held-out real photos (closer to a training photo than 99% of new photos get).
                     CLIP is not a copy detector (SSCD would be), so the image grid written
                     beside the results (near_copies.jpg) is there to check what "near copy" means.

Augmented images come from the training photos, so they are copies by construction: they are the
reference for what memorization looks like. Needs data/augmented.

    python -m pipelines.analysis.synthetic_quality --results results/final
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from pipelines import common, tracking

SETS = ("train", "val", "test", "synthetic", "augmented")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results/final"),
                   help="Folder with species_analysis.csv (per-species gains)")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/quality"))
    p.add_argument("--out", type=Path, default=None, help="Default: <results>/synthetic_quality*")
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--k", type=int, default=3, help="Neighbours for the precision/recall radii")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- features

def image_sets(args, classes, preprocess):
    return {"train": common.SplitDataset(args.splits / "train.csv", preprocess),
            "val": common.SplitDataset(args.splits / "val.csv", preprocess),
            "test": common.SplitDataset(args.splits / "test.csv", preprocess),
            "synthetic": common.synthetic_dataset(args.synthetic_dir, classes, preprocess),
            "augmented": common.synthetic_dataset(args.augmented_dir, classes, preprocess)}


def frozen_features(args):
    """Frozen-CLIP features (normalised, as the main model sees them) of every set, cached."""
    key = hashlib.md5(json.dumps({"splits": tracking.splits_md5(args.splits),
                                  "synthetic": tracking.synthetic_md5(args.synthetic_dir),
                                  "augmented": tracking.synthetic_md5(args.augmented_dir)}).encode()).hexdigest()[:12]
    path = args.cache_dir / f"frozen_{key}.pt"
    if path.exists():
        print(f"Using cached features {path}")
        return torch.load(path, map_location="cpu", weights_only=False)
    model, preprocess = common.load_clip(args.device)
    classes = common.load_classes(args.splits)
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), args.device)
    clf = common.Classifier(model.visual, head)
    sets = image_sets(args, classes, preprocess)
    data = {"classes": classes, "features": {}, "paths": {}}
    with torch.no_grad():
        for name, dataset in sets.items():
            x, y = common.extract_features(clf, dataset, args)
            data["features"][name] = (x.float().cpu(), y.cpu())
            data["paths"][name] = [p for p, _ in dataset.samples] if hasattr(dataset, "samples") \
                else pd.read_csv(args.splits / f"{name}.csv")["path"].tolist()
            print(f"  features of {name}: {len(dataset)} images")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


# ---------------------------------------------------------------- measures

def knn_radius(points, k):
    """Distance from each point to its k-th nearest other point of the same set."""
    d = 1 - points @ points.T
    d.fill_diagonal_(float("inf"))
    return d.topk(min(k, len(points) - 1), largest=False).values[:, -1]


def inside(queries, points, radius):
    """Share of queries within the radius of at least one point (the k-NN manifold)."""
    d = 1 - queries @ points.T
    return (d <= radius[None, :]).any(1).float().mean().item()


def mean_pairwise(x):
    d = 1 - x @ x.T
    n = len(x)
    return ((d.sum() - d.diagonal().sum()) / (n * (n - 1))).item()


def species_measures(f, n, k, gen):
    tx, ty = f["train"]
    vx, vy = f["val"]
    held_x = torch.cat([f["val"][0], f["test"][0]])
    held_y = torch.cat([f["val"][1], f["test"][1]])
    # Threshold for "near copy": 99th percentile of a held-out real photo's similarity to the
    # nearest training photo of its species.
    held_sim = torch.cat([(held_x[held_y == c] @ tx[ty == c].T).max(1).values for c in range(n)])
    copy_threshold = torch.quantile(held_sim, 0.99).item()

    rows = []
    for c in range(n):
        real = tx[ty == c]
        centroid = F.normalize(real.mean(0), dim=0)
        real_radius = knn_radius(real, k)
        val_c = vx[vy == c]
        val16 = val_c[torch.randperm(len(val_c), generator=gen)[:len(real)]]
        held_c = held_x[held_y == c]
        groups = {"val": val_c, "test": f["test"][0][f["test"][1] == c],
                  "synthetic": f["synthetic"][0][f["synthetic"][1] == c],
                  "augmented": f["augmented"][0][f["augmented"][1] == c]}
        ref_dist = (1 - groups["val"] @ centroid).mean().item()
        row = {"label": c, "copy_threshold": copy_threshold,
               "pairwise_dist_train": mean_pairwise(real), "pairwise_dist_heldout": mean_pairwise(held_c)}
        set_radius = {}
        for name in ("synthetic", "augmented"):
            set_radius[name] = knn_radius(groups[name], k)
        for name, x in groups.items():
            cd = (1 - x @ centroid).mean().item()
            nn_all = (x @ tx.T).argmax(1)
            sim_train = (x @ real.T).max(1).values
            sim_val16 = (x @ val16.T).max(1).values
            row.update({
                f"centroid_dist_{name}": cd,
                f"fidelity_ratio_{name}": cd / ref_dist,
                f"wrong_nn_{name}": (ty[nn_all] != c).float().mean().item(),
                f"precision_{name}": inside(x, real, real_radius),
                f"nn_sim_train_{name}": sim_train.mean().item(),
                f"near_copy_{name}": (sim_train > copy_threshold).float().mean().item(),
            })
            if name != "val":  # val16 is drawn from val itself
                row[f"memo_gap_{name}"] = (sim_train - sim_val16).mean().item()
            if name in set_radius:
                row[f"pairwise_dist_{name}"] = mean_pairwise(x)
                row[f"recall_{name}"] = inside(held_c, x, set_radius[name])
        rows.append(row)
    return pd.DataFrame(rows), copy_threshold


def near_copy_grid(data, out, n_pairs=12):
    """The synthetic images most similar to a training photo of their species, beside that photo."""
    try:
        from PIL import Image
    except ImportError:
        return
    tx, ty = data["features"]["train"]
    sx, sy = data["features"]["synthetic"]
    sim = sx @ tx.T
    sim[sy[:, None] != ty[None, :]] = -1
    best, idx = sim.max(1)
    order = best.argsort(descending=True)
    picks, used = [], set()
    for i in order.tolist():  # one pair per training photo, so the grid isn't one photo 12 times
        if idx[i].item() in used:
            continue
        used.add(idx[i].item())
        picks.append((i, idx[i].item(), best[i].item()))
        if len(picks) == n_pairs:
            break
    size = 192
    grid = Image.new("RGB", (8 * size, ((n_pairs + 3) // 4) * size), "white")
    for j, (si, ti, _) in enumerate(picks):
        for side, path in enumerate([data["paths"]["synthetic"][si], data["paths"]["train"][ti]]):
            try:
                im = Image.open(path).convert("RGB")
            except OSError:
                continue
            im.thumbnail((size, size))
            grid.paste(im, ((j % 4) * 2 * size + side * size, (j // 4) * size))
    grid.save(out)
    return [s for _, _, s in picks]


def correlate(table, measures, gains):
    rows = []
    for m in measures:
        for g in gains:
            ok = table[[m, g]].dropna()
            rho, p = spearmanr(ok[m], ok[g])
            rows.append({"measure": m, "gain": g, "spearman": rho, "p": p, "n": len(ok)})
    out = pd.DataFrame(rows)
    # Benjamini-Hochberg q-values over every test in the table.
    order = out["p"].rank(method="first")
    q = (out["p"] * len(out) / order).sort_values(ascending=False).cummin()
    out["q_bh"] = q.reindex(out.index).clip(upper=1)
    return out


def main(argv=None):
    args = parse_args(argv)
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)
    data = frozen_features(args)
    n = len(data["classes"])
    f = data["features"]
    gen = torch.Generator().manual_seed(args.seed)
    table, threshold = species_measures(f, n, args.k, gen)
    table.insert(1, "species", data["classes"])

    sims = near_copy_grid(data, out / "near_copies.jpg")
    if sims:
        print(f"near_copies.jpg: top synthetic-training pairs, similarity {sims[0]:.3f} to {sims[-1]:.3f} "
              f"(near-copy threshold {threshold:.3f})")

    # Overview: each measure per set, mean over species.
    overview = []
    for stem in ("centroid_dist", "fidelity_ratio", "wrong_nn", "precision", "pairwise_dist", "recall",
                 "nn_sim_train", "memo_gap", "near_copy"):
        row = {"measure": stem}
        for name in ("train", "heldout", "val", "test", "synthetic", "augmented"):
            col = f"{stem}_{name}"
            if col in table:
                row[name] = table[col].mean()
        overview.append(row)
    overview = pd.DataFrame(overview).set_index("measure")

    gains_file = args.results / "species_analysis.csv"
    if gains_file.exists():
        gains = pd.read_csv(gains_file).set_index("class")
        table = table.join(gains.drop(columns=["species"]), on="label")
        # Synthetic minus augmentation, matched pair by pair: why does augmentation win per species?
        for synth, aug in (("2-1", "2A-1"), ("5-4", "5A-4"), ("3-1", "3C-1"), ("8-4", "8C-4")):
            if f"gain_{synth}" in table and f"gain_{aug}" in table:
                table[f"synth_minus_aug_{synth.split('-')[0]}"] = table[f"gain_{synth}"] - table[f"gain_{aug}"]
        measures = [f"{s}_synthetic" for s in ("fidelity_ratio", "wrong_nn", "precision", "pairwise_dist",
                                                "recall", "memo_gap", "near_copy")]
        measures += ["pairwise_dist_heldout"]
        gain_cols = [c for c in table.columns if c.startswith(("gain_", "synth_minus_aug_"))
                     and not c.endswith(("2A-1", "3C-1", "5A-4", "8C-4", "7-6"))] + ["synthetic_only"]
        corr = correlate(table, measures, gain_cols)
        corr.to_csv(out / "synthetic_quality_correlation.csv", index=False)
    else:
        corr = None
        print(f"No {gains_file}: run species_analysis first for the correlations")

    table.to_csv(out / "synthetic_quality.csv", index=False)
    overview.to_csv(out / "synthetic_quality_overview.csv")
    info = {**tracking.provenance(args, args.synthetic_dir), "copy_threshold": threshold, "k": args.k}
    (out / "synthetic_quality_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    pd.set_option("display.width", 200)
    print("Mean over species (cosine distances on frozen CLIP features):")
    print(overview.round(3).to_string())
    if corr is not None:
        print("\nSpearman, measure of the synthetic images vs per-species gain (n = species):")
        print(corr.pivot(index="measure", columns="gain", values="spearman").round(2).to_string())
        strong = corr[corr["q_bh"] < 0.1].sort_values("p")
        print("\nq < 0.1 (Benjamini-Hochberg):" if len(strong) else "\nNothing with q < 0.1 (Benjamini-Hochberg).")
        if len(strong):
            print(strong.round(3).to_string(index=False))
    print(f"\nWrote {out}/synthetic_quality*.csv")


if __name__ == "__main__":
    main()
