"""Which head to trust: better routers for the per-stage experts of continual/frozen.py (frozen CLIP).

In continual/frozen.py, one head per stage reaches 60.3% (2 stages) and 74.9% (5 stages) when told
the right stage, but the best real router only 45.8% and 41.7%: picking the stage is the
bottleneck. This script tries cheaper and stronger routers on the same cached features,
splits and seeds (run continual/frozen.py first; it writes the feature cache). CPU is enough.

  experts_concat          every expert's scores side by side, highest wins (reference)
  experts_router_stats    diagonal Gaussian per species (reference, as continual/frozen.py)
  experts_router_oracle   the true stage (upper bound)
  router_maxprob          the expert most confident in its own top species (nothing kept)
  router_entropy          the expert with the lowest-entropy prediction (nothing kept)
  router_mahalanobis      species means + one shared covariance (shrunk), nearest mean's
                          stage (LDA-style; 1 MB for the covariance)
  router_lda_species      the same Mahalanobis scores used directly as a classifier over all
                          species (no experts; FSCIL "frozen statistics" baselines do this)
  router_stats_linear     a linear stage classifier trained on features sampled from the
                          per-species statistics (0.1 MB)
  calib_stats             each expert's scores rescaled (scale + offset) on features sampled
                          from the statistics, then highest wins (calib_synth without the generator)
  head_stats              one head with replayed sampled features (reference, as continual/frozen.py)
  ensemble_head_concat    average of head_stats' and the calibrated experts' probabilities

    python -m pipelines.continual.routers --stages 2     # results/continual/routers_stages2/
    python -m pipelines.continual.routers --stages 5
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pipelines import tracking
from pipelines.continual.frozen import (BYTES_PER_FLOAT, class_stats, load_features, log_likelihood, masked, new_head,
                                 parse_args as continual_args, sample_stats, scores, train_head, train_module)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=None, help="Default: results/continual/routers_stages<N>")
    p.add_argument("--shrinkage", type=float, default=0.5, help="Shared covariance: (1-a) S + a tr(S)/d I")
    own, rest = p.parse_known_args(argv)
    args = continual_args(rest)  # --stages, --splits-n, --seeds, --steps, --lr, ... as continual/frozen.py
    args.shrinkage = own.shrinkage
    args.out = own.out or Path(f"results/continual/routers_stages{args.stages}")
    return args


def run_split(data, split, seed, args):
    device, b, n_stages = args.device, args.batch, args.stages
    n_classes = len(data["classes"])
    order = np.random.default_rng(10_000 + split).permutation(n_classes)  # as continual/frozen.py
    groups = [sorted(g.tolist()) for g in np.array_split(order, n_stages)]
    stage_of = torch.empty(n_classes, dtype=torch.long, device=device)
    for t, group in enumerate(groups):
        stage_of[torch.tensor(group, device=device)] = t
    seen = [stage_of <= t for t in range(n_stages)]
    only = [stage_of == t for t in range(n_stages)]
    f = {name: (x.to(device), y.to(device)) for name, (x, y) in data["features"].items()}
    train_x, train_y = f["train"]
    test_x, test_y = f["test"]
    test_stage = stage_of[test_y]
    dim = train_x.shape[1]
    rows = []

    def seeded():
        torch.manual_seed(1_000 * split + seed)
        return torch.Generator().manual_seed(1_000 * split + seed)

    def record(method, pred, kept_bytes, seconds, stage_pred=None):
        rows.append({"method": method, "split": split, "seed": seed, "stages": n_stages,
                     **scores(pred, test_y, stage_of, stage_pred), "kept_bytes": kept_bytes,
                     "train_seconds": seconds})

    def part(cls_mask):
        keep = cls_mask[train_y]
        return train_x[keep], train_y[keep]

    # Statistics of each species, from its photos while they were there.
    means = torch.zeros(n_classes, dim, device=device)
    var = torch.zeros(n_classes, dim, device=device)
    for group in groups:
        m, v = class_stats(*part(torch.isin(torch.arange(n_classes, device=device),
                                            torch.tensor(group, device=device))), group)
        means[group], var[group] = m, v
    old_all = sum(groups[:-1], [])
    stats_bytes = 2 * len(old_all) * dim * BYTES_PER_FLOAT

    # Shared covariance, accumulated stage by stage from each stage's photos (centred on their
    # own species' means), so nothing but the running sum is kept between stages.
    scatter, count = torch.zeros(dim, dim, device=device), 0
    for group in groups:
        x, y = part(torch.isin(torch.arange(n_classes, device=device), torch.tensor(group, device=device)))
        centred = x - means[y]
        scatter += centred.T @ centred
        count += len(x) - len(group)
    cov = scatter / count
    a = args.shrinkage
    cov = (1 - a) * cov + a * cov.trace() / dim * torch.eye(dim, device=device)
    precision = torch.linalg.inv(cov)
    cov_bytes = dim * dim * BYTES_PER_FLOAT

    # One expert per stage, as continual/frozen.py.
    start = time.perf_counter()
    experts, expert_scores = [], []
    for t in range(n_stages):
        seeded()
        experts.append(train_head(new_head(data, device), [(*part(only[t]), b, 1.0)], only[t], args))
        with torch.no_grad():
            expert_scores.append(masked(experts[-1](test_x), only[t]))
    experts_seconds = time.perf_counter() - start
    stacked = torch.stack(expert_scores)
    within = stacked.argmax(-1)

    def routed(method, stage_pick, kept_bytes, seconds=0.0):
        pick = within.gather(0, stage_pick[None]).squeeze(0)
        record(method, pick, kept_bytes, experts_seconds + seconds, stage_pred=stage_pick)

    with torch.no_grad():
        record("experts_concat", stacked.max(0).values.argmax(-1), 0, experts_seconds)
        routed("experts_router_oracle", test_stage, 0)
        ll = torch.stack([log_likelihood(test_x, means[g], var[g]).max(-1).values for g in groups])
        routed("experts_router_stats", ll.argmax(0), stats_bytes)

        probs = torch.stack([s.softmax(-1) for s in expert_scores])          # (stages, photos, species)
        routed("router_maxprob", probs.max(-1).values.argmax(0), 0)
        entropy = -(probs.clamp_min(1e-12).log() * probs).sum(-1)
        routed("router_entropy", entropy.argmin(0), 0)

        diff = test_x[:, None, :] - means[None]                              # (photos, species, dim)
        maha = -torch.einsum("psd,de,pse->ps", diff, precision, diff)        # higher = closer
        routed("router_mahalanobis", stage_of[maha.argmax(-1)], stats_bytes // 2 + cov_bytes)
        record("router_lda_species", maha.argmax(-1), stats_bytes // 2 + cov_bytes, 0.0)

    # Stage classifier on features sampled from every stage's statistics.
    gen = seeded()
    start = time.perf_counter()
    sx, sy = sample_stats(means, var, list(range(n_classes)), args.per_class, device, gen)
    router = nn.Linear(dim, n_stages).to(device)
    train_module(router, sx, stage_of[sy], args.router_steps, 1e-2,
                 lambda out, yb, _: F.cross_entropy(out * 30, yb), device)
    with torch.no_grad():
        routed("router_stats_linear", (router(test_x) * 30).argmax(-1), stats_bytes, time.perf_counter() - start)

    # Rescale each expert (scale + offset) on features sampled from the statistics.
    seeded()
    start = time.perf_counter()
    calib = nn.Parameter(torch.tensor([1.0, 0.0] * n_stages, device=device))
    opt = torch.optim.Adam([calib], lr=1e-2)
    with torch.no_grad():
        s_scores = torch.stack([masked(e(sx), only[t]) for t, e in enumerate(experts)])

    def calibrated(s):
        scaled = s * calib[0::2, None, None] + calib[1::2, None, None]
        return torch.stack([torch.where(only[t], scaled[t], torch.full_like(scaled[t], -1e4))
                            for t in range(n_stages)]).max(0).values

    for _ in range(args.router_steps):
        loss = F.cross_entropy(calibrated(s_scores), sy)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        calib_test = calibrated(stacked)
        record("calib_stats", calib_test.argmax(-1), stats_bytes, experts_seconds + time.perf_counter() - start)

    # One head with sampled-feature replay (head_stats in continual/frozen.py), and its ensemble with the experts.
    start = time.perf_counter()
    head = None
    for t in range(n_stages):
        gen = seeded()
        fresh = new_head(data, device)
        if head is not None:
            fresh.load_state_dict(head.state_dict())
        head = fresh
        sources = [(*part(only[t]), b, 1.0)]
        if t > 0:
            old = sum(groups[:t], [])
            sources = [(*part(only[t]), b, 0.5),
                       (*sample_stats(means[old], var[old], old, args.per_class, device, gen), b, 0.5)]
        train_head(head, sources, seen[t], args)
    with torch.no_grad():
        head_probs = head(test_x).softmax(-1)
        record("head_stats", head_probs.argmax(-1), stats_bytes, time.perf_counter() - start)
        ensemble = 0.5 * head_probs + 0.5 * calib_test.softmax(-1)
        record("ensemble_head_concat", ensemble.argmax(-1), stats_bytes,
               experts_seconds + time.perf_counter() - start)
    return rows


def main(argv=None):
    args = parse_args(argv)
    data, cache = load_features(args)
    rows = []
    for split in range(args.splits_n):
        for seed in range(args.seeds):
            print(f"== split {split}, seed {seed}")
            rows += run_split(data, split, seed, args)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "router_runs.csv", index=False)
    metrics = ["accuracy", "accuracy_old", "accuracy_new", "stage_accuracy", "macro_f1", "kept_bytes"]
    summary = runs.groupby("method", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "runs", runs.groupby("method", sort=False).size())
    summary.to_csv(args.out / "router_summary.csv")
    args.seed = list(range(args.seeds))
    info = {**tracking.provenance(args, args.synthetic_dir), "features_cache": str(cache)}
    (args.out / "router_run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    show = summary[["accuracy_mean", "accuracy_std", "accuracy_old_mean", "accuracy_new_mean",
                    "stage_accuracy_mean"]] * 100
    show["kept_MB"] = summary["kept_bytes_mean"] / 1e6
    print(show.round(1).to_string())
    print(f"Wrote {args.out / 'router_runs.csv'} and {args.out / 'router_summary.csv'}")


if __name__ == "__main__":
    main()
