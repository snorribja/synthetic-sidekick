"""Correct stale statistics: when CLIP is fine-tuned at stage 2, can the stored feature statistics of
the old species be moved to where the new encoder puts them? (documents/experiment_design.md, 11-12)

Step 2 (continual/finetune.py) found that fine-tuning at stage 2 makes the stored statistics useless
(ft_stats 28.5%, as good as keeping nothing: the old means' cosine with their true position fell to
0.46), while images, which can be passed through the new encoder, still work (DataDream distillation
45.1%). Statistics are tiny (0.06 MB) and, with frozen CLIP, the best memory there is (LDA 54.4%).
So: keep the statistics, and use something passed through both encoders to measure how far each old
species moved. Probes of the drift (all applied as mean_new = stored mean + estimated drift):

  stale        no correction (step 2's ft_stats setting, re-fitted post hoc)
  synth        DataDream images of each old species through the stage-1 and stage-2 encoders; the
               species' drift is the change in their mean. Works if the real-synthetic gap is
               carried along unchanged (measured below), since the gap then cancels.
  sdc          Semantic drift compensation (Yu et al., CVPR 2020): the drift of the new stage's real
               photos, weighted by their closeness to each old mean under the stage-1 encoder.
               Needs nothing kept.
  kept1_aug    one kept photo per old species and --aug-copies augmented copies of it (as continual/frozen.py)
  oracle       the old species' real photos through the stage-2 encoder (upper bound: means and spread)
  synth_direct the old species' statistics measured on DataDream images alone with the stage-2
               encoder, no stored statistics (what correction adds over replacing)

Each probe's statistics feed two classifiers on the stage-2 encoder's features:
  head_<probe>  the stage-2 model's head retrained on the new photos plus features sampled from the
                corrected statistics (half the loss each), as freeze_stats in step 2
  lda_<probe>   species means + one shared covariance (shrunk), as continual/routers.py; the
                covariance is the running sum kept between stages (stage-1 scatter from the stage-1
                encoder, stage-2 scatter from the stage-2 encoder), the same for every probe except
                the oracle, which uses the stage-2 encoder for both
References: ft_none (stage-2 model as is), lda_frozen (original CLIP throughout, as step 1), lda_freeze1
(fine-tune at stage 1, then freeze; statistics never go stale).

Per probe, also how good the drift estimate is: cosine with the true drift, and the remaining error
of the corrected means relative to the stale ones (1 = no better than not correcting, 0 = exact).

Gap stability (folds in "does the gap stay the same after fine-tuning?"): per species, real - DataDream
mean feature under the original CLIP encoder, the stage-1 and the stage-2 encoder; cosine between
encoders and norms, for species each encoder was trained on and those it wasn't. Control: real -
augmented. A stable gap is what the synth probe and DREAM-style corrections rely on.

Only --stages 2. The stage-1 and stage-2 encoders are saved (fp16, ~170 MB each) under --encoder-dir,
so later analyses need no retraining. A finished split and seed is skipped on a rerun.

    python -m pipelines.continual.drift                 # 3 splits x 2 seeds, results/drift/
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Subset

from pipelines import common, tracking
from pipelines.continual.frozen import (BYTES_PER_FLOAT, AugmentedPhotos, class_stats, memory_order, sample_stats,
                                 scores, train_head)
from pipelines.continual.finetune import features, finetune_stage, photos

PROBES = ["stale", "synth", "sdc", "kept1_aug", "oracle", "synth_direct"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--lora", type=Path,
                   default=Path("outputs/datadream/fungi/shot16_seed0_tpl1/lr0.0001_epoch200/dataset-wise/"
                                "pytorch_lora_weights.safetensors"))
    p.add_argument("--out", type=Path, default=Path("results/drift"))
    p.add_argument("--encoder-dir", type=Path, default=Path("outputs/drift"))
    p.add_argument("--no-save-encoders", action="store_true")
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--splits-n", type=int, default=3, help="As continual/finetune.py")
    p.add_argument("--seeds", type=int, default=2, help="As continual/finetune.py")
    p.add_argument("--ft-steps", type=int, default=400)
    p.add_argument("--ft-lr", type=float, default=2e-5)
    p.add_argument("--ft-weight-decay", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--head-steps", type=int, default=1600)
    p.add_argument("--head-lr", type=float, default=3e-2)
    p.add_argument("--per-class", type=int, default=200, help="Features sampled per species from statistics")
    p.add_argument("--kd-temperature", type=float, default=2.0)
    p.add_argument("--memory-seed", type=int, default=0)
    p.add_argument("--aug-copies", type=int, default=200, help="kept1_aug: augmented copies of the kept photo")
    p.add_argument("--sdc-sigma", type=float, default=0.3, help="SDC: width of the closeness weights")
    p.add_argument("--shrinkage", type=float, default=0.5, help="LDA covariance: (1-a) S + a tr(S)/d I")
    args = p.parse_args(argv)
    args.stages = 2
    return args


# ---------------------------------------------------------------- statistics and classifiers

def means_of(x, y, classes):
    return torch.stack([x[y == c].mean(0) for c in classes])


def scatter(x, y, means, classes):
    """Within-species scatter matrix and its degrees of freedom (means: one row per entry of classes)."""
    index = {c: i for i, c in enumerate(classes)}
    keep = torch.isin(y, torch.tensor(classes, device=y.device))
    x, y = x[keep], y[keep]
    centred = x - means[torch.tensor([index[int(c)] for c in y], device=x.device)]
    return centred.T @ centred, len(x) - len(classes)


def lda_predict(test_x, means, scat, dof, shrinkage):
    dim = means.shape[1]
    cov = scat / dof
    cov = (1 - shrinkage) * cov + shrinkage * cov.trace() / dim * torch.eye(dim, device=cov.device)
    precision = torch.linalg.inv(cov)
    out = []
    for chunk in test_x.split(512):
        diff = chunk[:, None, :] - means[None]
        out.append(torch.einsum("psd,de,pse->ps", diff, precision, diff).argmin(-1))
    return torch.cat(out)


def sdc_drift(a_new, b_new, old_means, sigma):
    """Yu et al. 2020: each old mean moves by the weighted mean drift of the current data,
    weights exp(-|a - mean|^2 / 2 sigma^2) on the old encoder's features a."""
    v = b_new - a_new
    d2 = torch.cdist(old_means, a_new) ** 2                    # (old species, new images)
    w = torch.exp(-(d2 - d2.min(1, keepdim=True).values) / (2 * sigma ** 2))  # shift for stability
    return (w @ v) / w.sum(1, keepdim=True)


def gap(real, other, classes):
    (rx, ry), (ox, oy) = real, other
    return means_of(rx, ry, classes) - means_of(ox, oy, classes)


# ---------------------------------------------------------------- one split and seed

def run_split(split, seed, args, base, lora_bytes, frozen):
    device, b = args.device, args.batch
    clip_model, preprocess, text_head, classes, train, order = base
    n = len(classes)
    perm = np.random.default_rng(10_000 + split).permutation(n)  # as continual/frozen.py and step 2
    groups = [sorted(g.tolist()) for g in np.array_split(perm, 2)]
    old, new = groups
    stage_of = torch.empty(n, dtype=torch.long, device=device)
    stage_of[torch.tensor(old, device=device)] = 0
    stage_of[torch.tensor(new, device=device)] = 1
    seen = [stage_of <= t for t in range(2)]
    run_seed = 1_000 * split + seed
    train_csv = args.splits / "train.csv"
    rows_of = {c: train.index[train.label == c].tolist() for c in range(n)}
    stage_photos = [photos(train_csv, sum((rows_of[c] for c in g), []), preprocess) for g in groups]
    all_photos = common.SplitDataset(train_csv, preprocess)
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)
    synth = common.synthetic_dataset(args.synthetic_dir, classes, preprocess)
    augmented = common.synthetic_dataset(args.augmented_dir, classes, preprocess)
    first = [order[c][0] for c in old]
    kept1 = AugmentedPhotos(train.loc[first, "path"].tolist(), train.loc[first, "label"].tolist(),
                            args.aug_copies, preprocess, args.memory_seed)
    dim = text_head.weight.shape[1]
    stats_bytes = 2 * len(old) * dim * BYTES_PER_FLOAT
    cov_bytes = dim * dim * BYTES_PER_FLOAT
    photo_bytes = {i: Path(p).stat().st_size for i, p in enumerate(train["path"])}

    def new_model():
        return common.Classifier(copy.deepcopy(clip_model.visual), copy.deepcopy(text_head)).to(device).float()

    # ---- the two encoders: stage 1 on the old species, stage 2 on the new species only (step 2's ft_none)
    torch.manual_seed(run_seed)
    start = time.perf_counter()
    stage1 = new_model()
    finetune_stage(stage1, [(stage_photos[0], b, "ce", 1.0)], seen[0], args, run_seed)
    torch.manual_seed(run_seed + 1)
    stage2 = copy.deepcopy(stage1)
    finetune_stage(stage2, [(stage_photos[1], b, "ce", 1.0)], seen[1], args, run_seed + 100)
    train_seconds = time.perf_counter() - start
    if not args.no_save_encoders:
        args.encoder_dir.mkdir(parents=True, exist_ok=True)
        for t, model in ((1, stage1), (2, stage2)):
            torch.save({"state": {k: v.half() for k, v in model.state_dict().items()}, "groups": groups,
                        "split": split, "seed": seed, "stage": t},
                       args.encoder_dir / f"split{split}_seed{seed}_stage{t}.pt")

    # ---- features through both encoders
    start = time.perf_counter()
    f = {}
    for name, model in (("e1", stage1), ("e2", stage2)):
        f[name] = {"train": features(model, all_photos, args), "test": features(model, test_set, args),
                   "synth": features(model, synth, args), "aug": features(model, augmented, args),
                   "kept1": features(model, kept1, args)}
    extract_seconds = time.perf_counter() - start
    with torch.no_grad():
        ft_none_logits = stage2.head(f["e2"]["test"][0])
    test_y = f["e2"]["test"][1]

    def sub(xy, cls):
        x, y = xy
        keep = torch.isin(y, torch.tensor(cls, device=y.device))
        return x[keep], y[keep]

    # stored when the old species were learned (stage-1 encoder): means, spread, stage-1 scatter
    mu1, var1 = class_stats(*sub(f["e1"]["train"], old), old)
    scat1, dof1 = scatter(*sub(f["e1"]["train"], old), mu1, old)
    # stage 2: new species with the stage-2 encoder
    new_x, new_y = sub(f["e2"]["train"], new)
    mu_new, _ = class_stats(new_x, new_y, new)
    scat2, dof2 = scatter(new_x, new_y, mu_new, new)
    # the truth (only for the oracle and for scoring the estimates)
    mu_true, var_true = class_stats(*sub(f["e2"]["train"], old), old)
    scat_true, dof_true = scatter(*sub(f["e2"]["train"], old), mu_true, old)
    true_drift = mu_true - mu1

    a_new, _ = sub(f["e1"]["train"], new)
    b_new, _ = sub(f["e2"]["train"], new)
    drift = {
        "stale": torch.zeros_like(mu1),
        "synth": means_of(*sub(f["e2"]["synth"], old), old) - means_of(*sub(f["e1"]["synth"], old), old),
        "sdc": sdc_drift(a_new, b_new, mu1, args.sdc_sigma),
        "kept1_aug": means_of(*f["e2"]["kept1"], old) - means_of(*f["e1"]["kept1"], old),
    }
    stats = {name: (mu1 + d, var1) for name, d in drift.items()}
    stats["oracle"] = (mu_true, var_true)
    stats["synth_direct"] = class_stats(*sub(f["e2"]["synth"], old), old)
    lora = lora_bytes
    kept1_bytes = sum(photo_bytes[i] for i in first)
    extra_bytes = {"stale": 0, "synth": lora, "sdc": 0, "kept1_aug": kept1_bytes, "oracle": float("nan"),
                   "synth_direct": lora}

    estimates = []
    for name, (mu, _) in stats.items():
        est = mu - mu1
        cos = F.cosine_similarity(est, true_drift, dim=-1) if name != "stale" else torch.zeros(len(old))
        err = (mu - mu_true).norm(dim=-1) / (mu1 - mu_true).norm(dim=-1)
        estimates.append({"probe": name, "split": split, "seed": seed,
                          "drift_cos_with_true": float(cos.mean()),
                          "mean_error_vs_stale": float(err.mean()),
                          "mean_cos_with_true_mean": float(F.cosine_similarity(mu, mu_true, dim=-1).mean()),
                          "true_drift_norm": float(true_drift.norm(dim=-1).mean()),
                          "stale_mean_cos_with_true": float(F.cosine_similarity(mu1, mu_true, dim=-1).mean())})

    rows = []

    def record(method, pred, kept_bytes, probe=None):
        rows.append({"method": method, "probe": probe, "split": split, "seed": seed,
                     **scores(pred, test_y, stage_of), "kept_bytes": kept_bytes,
                     "encoder_train_seconds": train_seconds, "extract_seconds": extract_seconds})
        r = rows[-1]
        print(f"  {method}: accuracy {r['accuracy']:.3f} (old {r['accuracy_old']:.3f}, new {r['accuracy_new']:.3f})")

    record("ft_none", ft_none_logits.argmax(-1), 0)
    hargs = argparse.Namespace(lr=args.head_lr, steps=args.head_steps, weight_decay=1e-4,
                               kd_temperature=args.kd_temperature, device=device, batch=b)
    all_classes = old + new
    test_x2 = f["e2"]["test"][0]
    for name, (mu, var) in stats.items():
        torch.manual_seed(run_seed + 2)
        gen = torch.Generator().manual_seed(run_seed + 1)
        sx, sy = sample_stats(mu, var, old, args.per_class, device, gen)
        head = copy.deepcopy(stage2.head)
        train_head(head, [(new_x, new_y, b, 0.5), (sx, sy, b, 0.5)], seen[1], hargs)
        with torch.no_grad():
            record(f"head_{name}", head(test_x2).argmax(-1), stats_bytes + extra_bytes[name], name)
        means = torch.cat([mu, mu_new])
        if name == "oracle":
            s, d = scat_true + scat2, dof_true + dof2
        else:
            s, d = scat1 + scat2, dof1 + dof2
        pred = lda_predict(test_x2, means, s, d, args.shrinkage)
        record(f"lda_{name}", torch.tensor(all_classes, device=device)[pred],
               stats_bytes // 2 + cov_bytes + extra_bytes[name], name)

    # references with an encoder that never changes after the old species were stored
    for method, xy_train, test_x in (("lda_frozen", frozen["train"], frozen["test"][0]),
                                     ("lda_freeze1", f["e1"]["train"], f["e1"]["test"][0])):
        m_old, m_new = means_of(*sub(xy_train, old), old), means_of(*sub(xy_train, new), new)
        s1, d1 = scatter(*sub(xy_train, old), m_old, old)
        s2, d2 = scatter(*sub(xy_train, new), m_new, new)
        pred = lda_predict(test_x, torch.cat([m_old, m_new]), s1 + s2, d1 + d2, args.shrinkage)
        record(method, torch.tensor(all_classes, device=device)[pred], stats_bytes // 2 + cov_bytes)

    # ---- gap stability: real - DataDream (and real - augmented) per species under each encoder
    gaps = []
    enc = {"e0": frozen, "e1": f["e1"], "e2": f["e2"]}
    for other in ("synth", "aug"):
        g = {e: gap(enc[e]["train"], enc[e][other], list(range(n))) for e in enc}
        for group_name, cls in (("old", old), ("new", new)):
            idx = torch.tensor(cls, device=device)
            for a, bb in (("e0", "e1"), ("e1", "e2"), ("e0", "e2")):
                ga, gb = g[a][idx], g[bb][idx]
                gaps.append({"split": split, "seed": seed, "pair": f"real-{other}", "species": group_name,
                             "encoders": f"{a}-{bb}", "cos_mean": float(F.cosine_similarity(ga, gb, dim=-1).mean()),
                             "norm_a": float(ga.norm(dim=-1).mean()), "norm_b": float(gb.norm(dim=-1).mean())})
            for e in enc:  # how shared the direction is under each encoder (leave-one-out cosine)
                ge = g[e][idx]
                loo = [(F.cosine_similarity(ge[i], (ge.sum(0) - ge[i]) / (len(ge) - 1), dim=0)) for i in range(len(ge))]
                gaps.append({"split": split, "seed": seed, "pair": f"real-{other}", "species": group_name,
                             "encoders": f"{e} shared", "cos_mean": float(torch.stack(loo).mean()),
                             "norm_a": float(ge.norm(dim=-1).mean()), "norm_b": float("nan")})
    del stage1, stage2, f
    return rows, estimates, gaps


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {k: args.out / f"drift_{k}.csv" for k in ("runs", "estimates", "gaps")}
    done = pd.read_csv(paths["runs"]) if paths["runs"].exists() else pd.DataFrame(columns=["split", "seed"])
    lora_bytes = args.lora.stat().st_size if args.lora.exists() else float("nan")

    clip_model, preprocess = common.load_clip(args.device)
    classes = common.load_classes(args.splits)
    text_head = common.zeroshot_head(clip_model, classes, common.load_prompt(args.splits), args.device)
    train = pd.read_csv(args.splits / "train.csv")
    frozen_clf = common.Classifier(clip_model.visual, text_head).to(args.device).float()
    frozen = {"train": features(frozen_clf, common.SplitDataset(args.splits / "train.csv", preprocess), args),
              "test": features(frozen_clf, common.SplitDataset(args.splits / "test.csv", preprocess), args),
              "synth": features(frozen_clf, common.synthetic_dataset(args.synthetic_dir, classes, preprocess), args),
              "aug": features(frozen_clf, common.synthetic_dataset(args.augmented_dir, classes, preprocess), args)}
    del frozen_clf
    base = (clip_model.cpu(), preprocess, text_head.cpu(), classes, train, memory_order(train, args.memory_seed))

    for split in range(args.splits_n):
        for seed in range(args.seeds):
            if ((done.split == split) & (done.seed == seed)).any():
                continue
            print(f"== split {split}, seed {seed}")
            out = run_split(split, seed, args, base, lora_bytes, frozen)
            for key, part in zip(("runs", "estimates", "gaps"), out):
                pd.DataFrame(part).to_csv(paths[key], mode="a", header=not paths[key].exists(), index=False)
            done = pd.concat([done, pd.DataFrame(out[0])], ignore_index=True)
            if args.device == "cuda":
                torch.cuda.empty_cache()

    runs, est, gaps = (pd.read_csv(paths[k]) for k in ("runs", "estimates", "gaps"))
    metrics = ["accuracy", "accuracy_old", "accuracy_new", "macro_f1", "kept_bytes"]
    summary = runs.groupby("method", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "runs", runs.groupby("method", sort=False).size())
    summary.to_csv(args.out / "drift_summary.csv")
    est_summary = est.groupby("probe", sort=False).mean(numeric_only=True).drop(columns=["split", "seed"])
    est_summary.to_csv(args.out / "drift_estimates_summary.csv")
    gap_summary = gaps.groupby(["pair", "species", "encoders"], sort=False)[["cos_mean", "norm_a", "norm_b"]].mean()
    gap_summary.to_csv(args.out / "gap_stability.csv")
    args.seed = list(range(args.seeds))
    info = {**tracking.provenance(args, args.synthetic_dir), "lora_bytes": lora_bytes}
    (args.out / "drift_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    pd.set_option("display.width", 200)
    show = summary[["runs", "accuracy_mean", "accuracy_std", "accuracy_old_mean", "accuracy_new_mean"]].copy()
    show.iloc[:, 1:] *= 100
    print(show.round(1).to_string())
    print("\nDrift estimates (mean over splits and seeds):")
    print(est_summary.round(3).to_string())
    print("\nGap stability:")
    print(gap_summary.round(3).to_string())


if __name__ == "__main__":
    main()
