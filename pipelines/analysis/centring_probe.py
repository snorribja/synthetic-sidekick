"""Gap or content? Train on synthetic images only, before and after removing the real-synthetic shift (CPU).

Trained alone, the DataDream images reach 37% (final layer, scenario S) or 32% (MLP helper), against
51% for augmented real photos, yet they sit as close to each species' centre as new real photos do
(fidelity ratio 1.01). If the images carry the species but sit in a shifted region of feature space,
removing the shift should rescue the synthetic-only model; if they don't, it stays near 32-37%.

Synthetic features (frozen CLIP, synthetic_quality.py's cache), transformed, then a model trained on
them alone with scenario S's settings (final layer from the text head, real validation picks the step):
  raw         as generated
  shared      + (mean of the 16x30 real training features - mean of the synthetic ones), renormalised.
              One vector for all species: needs only the real photos' overall mean, no labels.
  coral       shared, plus the synthetic covariance aligned to the real one (CORAL, shrunk).
  per_class   each species' synthetic mean moved onto its real training mean (uses real labels:
              a ceiling, and close to a nearest-class-mean classifier on the real photos)
References: ncm_real (nearest real class mean) and the text head alone (zero-shot).

    python -m pipelines.analysis.centring_probe --features outputs/quality/frozen_<key>.pt
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from pipelines import common


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"))
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--shrink", type=float, default=0.5, help="CORAL covariance shrinkage toward the diagonal")
    p.add_argument("--out", type=Path, default=Path("results/centring"))
    return p.parse_args(argv)


def norm(x):
    return F.normalize(x, dim=-1)


def coral(src, tgt, shrink):
    """Align src's covariance to tgt's (both shrunk toward their diagonal), keep tgt's mean."""
    def cov(x):
        c = torch.cov(x.T.double())
        return (1 - shrink) * c + shrink * torch.diag(torch.diag(c)) + 1e-6 * torch.eye(len(c), dtype=c.dtype)

    def power(c, p):
        e, v = torch.linalg.eigh(c)
        return v @ torch.diag(e.clamp_min(1e-9) ** p) @ v.T

    xs = src.double() - src.double().mean(0)
    out = xs @ power(cov(src), -0.5) @ power(cov(tgt), 0.5) + tgt.double().mean(0)
    return out.float()


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = torch.load(args.features, weights_only=False)
    f = data["features"]
    classes = data["classes"]
    n = len(classes)
    tx, ty = f["train"]
    sx, sy = f["synthetic"]
    test_x, test_y = f["test"]

    shift = tx.mean(0) - sx.mean(0)
    per_class = sx.clone()
    for c in range(n):
        per_class[sy == c] += tx[ty == c].mean(0) - sx[sy == c].mean(0)
    pools = {"raw": sx, "shared": norm(sx + shift), "coral": norm(coral(sx, tx, args.shrink)),
             "per_class": norm(per_class)}

    # how much of the gap each transform removes: distance of the pool's species means to the real ones
    real_means = torch.stack([tx[ty == c].mean(0) for c in range(n)])
    gap = {k: float(torch.stack([(v[sy == c].mean(0) - real_means[c]).norm() for c in range(n)]).mean())
           for k, v in pools.items()}

    ref = json.loads((args.results / "linear_synth_seed0.json").read_text())
    s = argparse.Namespace(**ref["settings"])
    s.device = "cpu"
    model, _ = common.load_clip("cpu")
    zeroshot = common.zeroshot_head(model, classes, common.load_prompt(args.splits), "cpu")
    del model

    rows = []

    def record(method, model_kind, seed, pred):
        acc = float((pred == test_y).float().mean()) * 100
        rows.append({"pool": method, "model": model_kind, "seed": seed, "accuracy": acc})
        print(f"  seed {seed} {model_kind:6s} {method:10s} {acc:.2f}")

    with torch.no_grad():
        record("zeroshot", "-", 0, zeroshot(test_x).argmax(-1))
        record("ncm_real", "-", 0, (norm(test_x) @ norm(real_means).T).argmax(-1))

    for seed in range(args.seeds):
        for name, x in pools.items():
            common.seed_everything(seed)
            head = torch.nn.Linear(zeroshot.in_features, n)
            head.load_state_dict(zeroshot.state_dict())
            common.train_on_features(head, [((x, sy), s.synthetic_batch)], f["val"], s.linear_steps, s.linear_lr,
                                     s, f"linear_{name}")
            common.seed_everything(seed)
            mlp = common.make_helper(zeroshot.in_features, n)
            common.train_on_features(mlp, [((x, sy), s.synthetic_batch)], f["val"], s.helper_steps, s.helper_lr,
                                     s, f"mlp_{name}")
            with torch.no_grad():
                record(name, "linear", seed, head(test_x).argmax(-1))
                record(name, "mlp", seed, mlp(test_x).argmax(-1))

    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "centring_runs.csv", index=False)
    summary = runs.groupby(["model", "pool"], sort=False).accuracy.agg(["mean", "std", "count"]).reset_index()
    summary["gap_to_real_means"] = summary.pool.map(gap)
    summary.to_csv(args.out / "centring_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
