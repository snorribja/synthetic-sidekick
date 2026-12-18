"""Continual learning with CLIP fine-tuned at every stage: step 2 of the continual test
(documents/experiment_design.md, section 11; step 1 is continual/frozen.py, with CLIP frozen).

With CLIP frozen, a per-species feature mean and spread (0.1 MB) remembered old species as
well as 10 kept photos, and far better than the DataDream generator (19.4 MB). That can't
carry over unchanged once CLIP itself is trained: stored statistics describe features the
old encoder made, while photos and generated images can be passed through the new one.
This script asks whether the generator earns its place when the backbone keeps changing.

Same setting as continual/frozen.py: the species arrive in --stages stages (random per split),
earlier stages' photos are gone except what a method keeps, and the test covers all
species with no hint of the stage (class-incremental). Each stage fine-tunes the CLIP
image encoder and the head (initialised from the text embeddings) for --ft-steps steps;
the final weights are kept (old species' validation photos are gone too).

Stage 1 is the same for every method, so it is trained once per split and seed.

Methods from stage 2 on, fine-tuning encoder and head (batch: 32 new photos + 32 of each kept source):
  ft_none            new photos only: forgetting
  ft_real_all        every old photo kept (upper bound)
  ft_real_k{k}       k old photos per species kept (--memory-k; 10 is about the LoRA's size)
  ft_stats           feature mean and spread per old species, measured with the encoder of the
                     stage that species was learned in; sampled features train the head only
  ft_synth           DataDream images of old species as labelled examples, plus new species' (so
                     "synthetic" can't mean "old")
  ft_synth_distill   the same, old species' images as distillation targets of the previous model
  ft_penalty         new photos only, plus an L2 pull towards the previous stage's weights
                     (--penalty; nothing kept but the old weights). Not run by default.
Fine-tune at stage 1 only, then freeze the encoder and train the head on its features
(the usual few-shot class-incremental recipe; stored statistics never go stale):
  freeze_none, freeze_stats, freeze_real_k{k}, freeze_synth

Measured per run: accuracy on all, old and new species, macro F1, forgetting, bytes kept,
training seconds, peak GPU memory, image passes (FLOPs ~ 35.1 GFLOPs per forward pass,
3x that per training pass) and, for ft_stats, how far the stored means have drifted
(cosine between each stored mean and the final encoder's mean of the same photos).

Each finished run is appended to ft_runs.csv at once; a rerun skips what is there.

    python -m pipelines.continual.finetune                       # 3 splits x 2 seeds, results/continual_ft/
    python -m pipelines.continual.finetune --splits-n 1 --seeds 1 --ft-steps 5 --head-steps 5   # quick check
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
from torch.utils.data import DataLoader, RandomSampler, Subset

from pipelines import common, tracking
from pipelines.continual.frozen import (BYTES_PER_FLOAT, class_stats, masked, memory_order, sample_stats,
                                 scores, train_head)

GFLOPS_FORWARD = 35.1  # CLIP ViT-B/16 image encoder, one 224 px image (flops.py)
FT_METHODS = ["ft_none", "ft_real_all", "ft_real_k10", "ft_stats", "ft_synth", "ft_synth_distill"]
FREEZE_METHODS = ["freeze_none", "freeze_stats", "freeze_real_k10", "freeze_synth"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--lora", type=Path,
                   default=Path("outputs/datadream/fungi/shot16_seed0_tpl1/lr0.0001_epoch200/dataset-wise/"
                                "pytorch_lora_weights.safetensors"))
    p.add_argument("--out", type=Path, default=Path("results/continual_ft"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--stages", type=int, default=2)
    p.add_argument("--splits-n", type=int, default=3, help="Random divisions of the species into stages")
    p.add_argument("--seeds", type=int, default=2, help="Training seeds per split")
    p.add_argument("--methods", nargs="+", default=FT_METHODS + FREEZE_METHODS,
                   help="ft_real_k{k} and freeze_real_k{k} take any k; ft_penalty is optional")
    p.add_argument("--ft-steps", type=int, default=400, help="Fine-tuning steps per stage")
    p.add_argument("--ft-lr", type=float, default=2e-5, help="As the final part-1 runs")
    p.add_argument("--ft-weight-decay", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=32, help="Images per source in each batch")
    p.add_argument("--penalty", type=float, default=1.0, help="ft_penalty: weight of sum((w - w_prev)^2)")
    p.add_argument("--head-steps", type=int, default=1600, help="freeze_*: head steps per stage (as continual/frozen.py)")
    p.add_argument("--head-lr", type=float, default=3e-2)
    p.add_argument("--per-class", type=int, default=200, help="Sampled features per species for *_stats")
    p.add_argument("--kd-temperature", type=float, default=2.0)
    p.add_argument("--memory-seed", type=int, default=0, help="Which photos are kept (as continual/frozen.py)")
    return p.parse_args(argv)


# ---------------------------------------------------------------- data

def photos(train_csv, rows, preprocess):
    """The training photos at the given row numbers of train.csv."""
    ds = common.SplitDataset(train_csv, preprocess)
    ds.paths = [ds.paths[i] for i in rows]
    ds.labels = [ds.labels[i] for i in rows]
    return ds


def endless(dataset, batch, steps, seed, args):
    """Batches of `batch` images for `steps` steps, every image once per pass."""
    sampler = RandomSampler(dataset, num_samples=steps * batch,
                            generator=torch.Generator().manual_seed(seed))
    return iter(DataLoader(dataset, batch_size=batch, sampler=sampler, drop_last=True,
                           num_workers=args.num_workers, pin_memory=args.device == "cuda",
                           persistent_workers=False))


@torch.no_grad()
def features(clf, dataset, args):
    x, y = common.extract_features(clf, dataset, args)
    return x.float(), y


# ---------------------------------------------------------------- one stage of fine-tuning

def finetune_stage(clf, image_sources, active, args, seed, feature_sources=(), teacher=None, penalty=None):
    """Fine-tune encoder and head for --ft-steps steps on one stage.

    image_sources: (dataset, batch, kind, share); kind "ce" (cross-entropy on its labels) or
      "kd" (match `teacher`'s distribution: (teacher model, its active species)).
      All image sources go through the encoder in one pass.
    feature_sources: (x, y, batch, share): features that train the head only.
    penalty: (weight, reference state dict): L2 pull towards the reference weights.
    Returns the number of training image passes."""
    clf.train()
    params = [p for p in clf.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.ft_lr, weight_decay=args.ft_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.ft_steps)
    loaders = [endless(ds, bs, args.ft_steps, seed + 17 * i, args) for i, (ds, bs, _, _) in enumerate(image_sources)]
    cyclers = [common.IndexCycler(len(x), bs, args.device) for x, _, bs, _ in feature_sources]
    sizes = [bs for _, bs, _, _ in image_sources]
    temp = args.kd_temperature
    ref = None
    if penalty is not None:
        ref = [penalty[1][name].to(args.device) for name, _ in clf.named_parameters()]
    passes = 0
    for _ in range(args.ft_steps):
        parts = [next(loader) for loader in loaders]
        images = torch.cat([p[0] for p in parts]).to(args.device, non_blocking=True)
        labels = torch.cat([p[1] for p in parts]).to(args.device, non_blocking=True)
        passes += len(images)
        with common.autocast(args.device):
            logits = clf(images)
        logits = masked(logits.float(), active)
        loss = 0.0
        for (_, _, kind, share), part, (part_images, target) in zip(
                image_sources, logits.split(sizes), zip(images.split(sizes), labels.split(sizes))):
            if kind == "ce":
                loss = loss + share * F.cross_entropy(part, target)
            else:
                model, model_active = teacher
                with torch.no_grad(), common.autocast(args.device):
                    soft = masked(model(part_images).float(), model_active)
                passes += len(part_images) / 3  # a forward pass is a third of a training pass
                loss = loss + share * temp ** 2 * F.kl_div(F.log_softmax(part / temp, -1),
                                                            F.softmax(soft / temp, -1), reduction="batchmean")
        for (x, y, _, share), cycler in zip(feature_sources, cyclers):
            idx = cycler.next()
            loss = loss + share * F.cross_entropy(masked(clf.head(x[idx]), active), y[idx])
        if penalty is not None:
            loss = loss + penalty[0] * sum(((p - r) ** 2).sum() for p, r in zip(clf.parameters(), ref))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    clf.eval()
    return passes


# ---------------------------------------------------------------- one split and seed

def run_split(split, seed, args, base, todo, lora_bytes):
    device, b, n_stages = args.device, args.batch, args.stages
    clip_model, preprocess, text_head, classes, train, order = base
    n_classes = len(classes)
    perm = np.random.default_rng(10_000 + split).permutation(n_classes)  # as continual/frozen.py
    groups = [sorted(g.tolist()) for g in np.array_split(perm, n_stages)]
    stage_of = torch.empty(n_classes, dtype=torch.long, device=device)
    for t, group in enumerate(groups):
        stage_of[torch.tensor(group, device=device)] = t
    seen = [stage_of <= t for t in range(n_stages)]
    run_seed = 1_000 * split + seed

    train_csv = args.splits / "train.csv"
    rows_of = {c: train.index[train.label == c].tolist() for c in range(n_classes)}
    stage_photos = [photos(train_csv, sum((rows_of[c] for c in g), []), preprocess) for g in groups]
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)
    synth = common.synthetic_dataset(args.synthetic_dir, classes, preprocess)
    synth_labels = np.array([synth.target_transform(t) for t in synth.targets])
    synth_of = lambda cls: Subset(synth, np.flatnonzero(np.isin(synth_labels, cls)).tolist())  # noqa: E731
    photo_bytes = [Path(p).stat().st_size for p in train["path"]]
    kept_rows = lambda cls, k: [i for c in cls for i in order[c][:k]]  # noqa: E731
    old_all = sum(groups[:-1], [])
    dim = text_head.weight.shape[1]
    stats_bytes = 2 * len(old_all) * dim * BYTES_PER_FLOAT
    gen_bytes = lora_bytes * (n_stages - 1)

    def new_model():
        clf = common.Classifier(copy.deepcopy(clip_model.visual), copy.deepcopy(text_head)).to(device)
        return clf.float()

    @torch.no_grad()
    def test_logits(clf):
        x, y = features(clf, test_set, args)
        return clf.head(x), y

    def stage_accuracy_of(logits, y, t):
        mask = stage_of[y] == t
        return float((masked(logits[mask], seen[t]).argmax(-1) == y[mask]).float().mean())

    # ---- stage 1, shared by every method
    torch.manual_seed(run_seed)
    start = time.perf_counter()
    common.reset_peak_memory(device)
    stage1 = new_model()
    passes1 = finetune_stage(stage1, [(stage_photos[0], b, "ce", 1.0)], seen[0], args, run_seed)
    seconds1 = time.perf_counter() - start
    logits1, test_y = test_logits(stage1)
    learned1 = stage_accuracy_of(logits1, test_y, 0)
    print(f"  stage 1: {seconds1:.0f} s, accuracy on its species {learned1:.3f}")
    with torch.no_grad():  # statistics of stage-1 species, with the encoder that learned them
        x1, y1 = features(stage1, stage_photos[0], args)
        stats = dict(zip(groups[0], zip(*class_stats(x1, y1, groups[0]))))

    results = []

    def record(method, logits, kept_bytes, seconds, passes, learned, extra=None):
        row = {"method": method, "split": split, "seed": seed, "stages": n_stages,
               **scores(logits.argmax(-1), test_y, stage_of),
               "accuracy_old_when_learned": float(np.mean(learned)), "kept_bytes": kept_bytes,
               "train_seconds": seconds, "peak_gpu_mb": common.peak_memory_mb(device),
               "train_image_passes": passes, "train_gflops": 3 * GFLOPS_FORWARD * passes,
               "old_classes": " ".join(map(str, old_all)), **(extra or {})}
        row["forgetting"] = row["accuracy_old_when_learned"] - row["accuracy_old"]
        results.append(row)
        print(f"  {method}: accuracy {row['accuracy']:.3f} (old {row['accuracy_old']:.3f}, "
              f"new {row['accuracy_new']:.3f}), {seconds:.0f} s")

    # ---- fine-tuning at every stage
    for method in [m for m in todo if m.startswith("ft_")]:
        torch.manual_seed(run_seed + 1)
        common.reset_peak_memory(device)
        start, passes, learned = time.perf_counter(), passes1, [learned1]
        clf, kept_bytes = copy.deepcopy(stage1), 0
        method_stats = dict(stats)
        extra = {}
        for t in range(1, n_stages):
            old = sum(groups[:t], [])
            new = (stage_photos[t], b, "ce", 1.0)
            sources, feature_sources, teacher, penalty = [new], [], None, None
            if method.startswith("ft_real_"):
                k = 10 ** 6 if method == "ft_real_all" else int(method.split("_k")[1])
                rows = kept_rows(old, k)
                sources = [new[:3] + (0.5,), (photos(train_csv, rows, preprocess), b, "ce", 0.5)]
                kept_bytes = sum(photo_bytes[i] for i in kept_rows(old_all, k))
            elif method == "ft_stats":
                means = torch.stack([method_stats[c][0] for c in old])
                var = torch.stack([method_stats[c][1] for c in old])
                gen = torch.Generator().manual_seed(run_seed + t)
                sources = [new[:3] + (0.5,)]
                feature_sources = [(*sample_stats(means, var, old, args.per_class, device, gen), b, 0.5)]
                kept_bytes = stats_bytes
            elif method == "ft_synth":
                sources = [new[:3] + (0.25,), (synth_of(groups[t]), b, "ce", 0.25), (synth_of(old), b, "ce", 0.5)]
                kept_bytes = gen_bytes
            elif method == "ft_synth_distill":
                teacher = (copy.deepcopy(clf).eval(), seen[t - 1])
                sources = [new[:3] + (0.25,), (synth_of(groups[t]), b, "ce", 0.25), (synth_of(old), b, "kd", 0.5)]
                kept_bytes = gen_bytes
            elif method == "ft_penalty":
                penalty = (args.penalty, {k: v.detach().clone() for k, v in clf.state_dict().items()})
            elif method != "ft_none":
                raise ValueError(f"Unknown method {method}")
            passes += finetune_stage(clf, sources, seen[t], args, run_seed + 100 * t,
                                     feature_sources, teacher, penalty)
            del teacher
            if t < n_stages - 1:
                with torch.no_grad():
                    xt, yt = features(clf, stage_photos[t], args)
                    method_stats.update(zip(groups[t], zip(*class_stats(xt, yt, groups[t]))))
            if t < n_stages - 1:
                learned.append(stage_accuracy_of(test_logits(clf)[0], test_y, t))
        seconds = seconds1 + time.perf_counter() - start
        logits, _ = test_logits(clf)
        if method == "ft_stats":  # how stale the stored means are by the end (diagnostic only)
            with torch.no_grad():
                xs, ys = features(clf, photos(train_csv, kept_rows(old_all, 10 ** 6), preprocess), args)
                now = class_stats(xs, ys, old_all)[0]
                stored = torch.stack([method_stats[c][0] for c in old_all])
                extra["stats_drift_cos"] = float(F.cosine_similarity(F.normalize(now, dim=-1),
                                                                     F.normalize(stored, dim=-1)).mean())
        record(method, logits, kept_bytes, seconds, passes, learned, extra)
        del clf

    # ---- fine-tune at stage 1, then freeze the encoder and train the head on its features
    freeze = [m for m in todo if m.startswith("freeze_")]
    if freeze:
        hargs = argparse.Namespace(lr=args.head_lr, steps=args.head_steps, weight_decay=1e-4,
                                   kd_temperature=args.kd_temperature, device=device)
        start = time.perf_counter()
        with torch.no_grad():
            f_test = features(stage1, test_set, args)[0]
            f_stage = [features(stage1, ds, args) for ds in stage_photos]
            f_synth = features(stage1, synth, args) if "freeze_synth" in freeze else None
        extract_seconds = time.perf_counter() - start
        all_stats = dict(stats)
        for t in range(1, n_stages):
            all_stats.update(zip(groups[t], zip(*class_stats(*f_stage[t], groups[t]))))
        x_all, y_all = torch.cat([f[0] for f in f_stage]), torch.cat([f[1] for f in f_stage])
        row_order = sum((sum((rows_of[c] for c in g), []) for g in groups), [])
        pos = {r: i for i, r in enumerate(row_order)}  # train.csv row -> position in x_all

        def part(x, y, cls):
            keep = torch.isin(y, torch.tensor(cls, device=device))
            return x[keep], y[keep]

        for method in freeze:
            torch.manual_seed(run_seed + 2)
            start = time.perf_counter()
            head, learned, kept_bytes = copy.deepcopy(stage1.head), [learned1], 0
            for t in range(1, n_stages):
                old = sum(groups[:t], [])
                new = (*f_stage[t], b, 1.0)
                sources = [new]
                if method.startswith("freeze_real_"):
                    k = int(method.split("_k")[1])
                    idx = torch.tensor([pos[r] for r in kept_rows(old, k)], device=device)
                    sources = [new[:3] + (0.5,), (x_all[idx], y_all[idx], b, 0.5)]
                    kept_bytes = sum(photo_bytes[i] for i in kept_rows(old_all, k))
                elif method == "freeze_stats":
                    means = torch.stack([all_stats[c][0] for c in old])
                    var = torch.stack([all_stats[c][1] for c in old])
                    gen = torch.Generator().manual_seed(run_seed + t)
                    sources = [new[:3] + (0.5,), (*sample_stats(means, var, old, args.per_class, device, gen), b, 0.5)]
                    kept_bytes = stats_bytes
                elif method == "freeze_synth":
                    sources = [new[:3] + (0.25,), (*part(*f_synth, groups[t]), b, 0.25),
                               (*part(*f_synth, old), b, 0.5)]
                    kept_bytes = gen_bytes
                elif method != "freeze_none":
                    raise ValueError(f"Unknown method {method}")
                train_head(head, sources, seen[t], hargs)
                if t < n_stages - 1:
                    with torch.no_grad():
                        learned.append(stage_accuracy_of(head(f_test), test_y, t))
            with torch.no_grad():
                logits = head(f_test)
            seconds = seconds1 + extract_seconds + time.perf_counter() - start
            record(method, logits, kept_bytes, seconds, passes1, learned)
    del stage1
    return results


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    runs_path = args.out / "ft_runs.csv"
    done = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame(columns=["split", "seed", "method"])
    lora_bytes = args.lora.stat().st_size if args.lora.exists() else float("nan")
    if not args.lora.exists():
        print(f"No LoRA at {args.lora}: the generator's size is left blank")

    clip_model, preprocess = common.load_clip(args.device)
    classes = common.load_classes(args.splits)
    text_head = common.zeroshot_head(clip_model, classes, common.load_prompt(args.splits), args.device)
    train = pd.read_csv(args.splits / "train.csv")
    base = (clip_model.cpu(), preprocess, text_head.cpu(), classes, train, memory_order(train, args.memory_seed))

    for split in range(args.splits_n):
        for seed in range(args.seeds):
            have = set(done.loc[(done.split == split) & (done.seed == seed), "method"])
            todo = [m for m in args.methods if m not in have]
            if not todo:
                continue
            print(f"== split {split}, seed {seed}: {', '.join(todo)}")
            rows = run_split(split, seed, args, base, todo, lora_bytes)
            new = pd.DataFrame(rows)
            new.to_csv(runs_path, mode="a", header=not runs_path.exists(), index=False)
            done = pd.concat([done, new], ignore_index=True)
            if args.device == "cuda":
                torch.cuda.empty_cache()

    runs = pd.read_csv(runs_path)
    runs = runs[runs.method.isin(args.methods)]
    metrics = ["accuracy", "accuracy_old", "accuracy_new", "accuracy_old_when_learned", "forgetting",
               "macro_f1", "kept_bytes", "train_seconds", "train_gflops", "peak_gpu_mb"]
    if "stats_drift_cos" in runs:
        metrics.append("stats_drift_cos")
    summary = runs.groupby("method", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "runs", runs.groupby("method", sort=False).size())
    summary.to_csv(args.out / "ft_summary.csv")
    args.seed = list(range(args.seeds))  # provenance() records a seed; here there are several
    info = {**tracking.provenance(args, args.synthetic_dir), "lora_bytes": lora_bytes, "n_classes": len(classes)}
    (args.out / "ft_run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    show = summary[["runs", "accuracy_mean", "accuracy_std", "accuracy_old_mean", "accuracy_new_mean",
                    "forgetting_mean", "kept_bytes_mean", "train_seconds_mean"]].copy()
    show.iloc[:, 1:6] *= 100
    show["kept_MB"] = show.pop("kept_bytes_mean") / 1e6
    print(show.round(1).to_string())
    print(f"Wrote {runs_path} and {args.out / 'ft_summary.csv'}")


if __name__ == "__main__":
    main()
