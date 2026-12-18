"""Continual learning with a frozen CLIP: what should be kept to remember old species?

Quick test of the continual-learning direction (documents/experiment_design.md, section 11).
The species arrive in two stages, "January" and "June" (half each, chosen at random per
--splits-n split). After January, its real training photos are gone except what a method
keeps. June is then learned, and the model is tested on all species at once, with no
hint of which stage a photo belongs to (class-incremental).

CLIP stays frozen, so everything trains on cached image features: the features are
computed once (and saved under --cache-dir), and every method then takes seconds.

Methods. "head_*": one linear head over all species (CLIP's text embeddings as the start,
like the main scenarios), trained on January, then on June plus what it kept:

  zeroshot                 CLIP with no training (reference)
  head_none                June only: shows forgetting
  head_real_all            all 16 January photos kept (upper bound)
  head_real_k{k}           k January photos per species kept (--memory-k)
  head_aug1                1 photo per species kept, replayed as --per-class augmented copies
  head_stats               per-species feature mean and spread kept; replays sampled features
  prototype                nearest class mean (means kept, no training)
  head_synth               DataDream images of January and June species as labelled examples
                           (June's too, so "synthetic" can't mean "January")
  head_synth_oldonly       the same, January's only (measures that shortcut)
  head_synth_top           the --top-k most CLIP-confident DataDream images per species
  head_synth_distill       DataDream images of January as distillation targets: match the
                           January model's outputs (GIFT / LoRA-Loop style)

"experts_*": a separate head per stage (frozen CLIP, nothing shared, so no forgetting
inside a head); the open question is which head to trust for a test photo:

  experts_concat           both heads' scores side by side, highest wins (nothing kept)
  experts_router_text      the stage of the species whose name CLIP matches best (nothing kept)
  experts_router_ae        one autoencoder per stage (MoE-Adapter's DDAS); lowest error wins
  experts_router_stats     per-species feature mean and spread; most likely species' stage wins
  experts_router_synth     a stage classifier trained on DataDream images of both stages
  experts_calib_synth      both heads' scores rescaled (scale + offset per head) on DataDream images
  experts_router_oracle    the true stage (upper bound for routing)

Measured per run: accuracy on all species, on January's and on June's, macro F1, January
accuracy right after January (forgetting = that minus January accuracy at the end), how
often the right stage is picked, bytes kept between stages, and training seconds.

--stages N splits the species into N stages instead of 2; "old" then means every stage but the
last, each method keeps its memory of all earlier stages, and a kept generator counts as one
LoRA per earlier stage (as LoRA-Loop keeps them). Forgetting is the accuracy on each earlier
stage's species right after that stage, averaged, minus their accuracy at the end.

Caveat: the DataDream LoRA was trained on all species at once, so it has seen later stages' photos.

    python -m pipelines.continual.frozen                       # 5 splits x 3 seeds, results/continual/
    python -m pipelines.continual.frozen --splits-n 1 --seeds 1 --steps 50   # quick check
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import Dataset

from pipelines import common, tracking

BYTES_PER_FLOAT = 4


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--lora", type=Path,
                   default=Path("outputs/datadream/fungi/shot16_seed0_tpl1/lr0.0001_epoch200/dataset-wise/"
                                "pytorch_lora_weights.safetensors"),
                   help="The DataDream LoRA: its size is what keeping the generator costs")
    p.add_argument("--out", type=Path, default=Path("results/continual"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/continual"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--stages", type=int, default=2, help="Stages the species arrive in (2: January and June)")
    p.add_argument("--splits-n", type=int, default=5, help="Random divisions of the species into stages")
    p.add_argument("--seeds", type=int, default=3, help="Training seeds per split")
    p.add_argument("--steps", type=int, default=1600, help="Head training steps per stage (main runs: 1,600)")
    p.add_argument("--lr", type=float, default=3e-2, help="Head learning rate (main runs: 3e-2)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=32, help="Images per source in each batch (32 new + 32 kept)")
    p.add_argument("--router-steps", type=int, default=500, help="Steps for autoencoders, routers, calibration")
    p.add_argument("--memory-k", type=int, nargs="+", default=[1, 2, 5, 10],
                   help="Real photos kept per species (10 is about the LoRA's size)")
    p.add_argument("--per-class", type=int, default=200, help="Augmented copies and sampled features per species")
    p.add_argument("--top-k", type=int, default=50, help="DataDream images kept per species in head_synth_top")
    p.add_argument("--kd-temperature", type=float, default=2.0)
    p.add_argument("--memory-seed", type=int, default=0, help="Which photos are kept (same for every split)")
    return p.parse_args(argv)


# ---------------------------------------------------------------- features

class AugmentedPhotos(Dataset):
    """`copies` augmented versions of each photo, as in make_augmented.py (shorter side 256,
    TrivialAugmentWide), made on the fly and reproducible: copy i always looks the same."""

    def __init__(self, paths, labels, copies, preprocess, seed):
        self.items = [(path, label) for path, label in zip(paths, labels) for _ in range(copies)]
        self.preprocess, self.seed = preprocess, seed
        self.resize, self.augment = T.Resize(256), T.TrivialAugmentWide()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        torch.manual_seed(self.seed * 1_000_003 + i)
        with Image.open(path) as image:
            image = self.augment(self.resize(image.convert("RGB")))
        return self.preprocess(image), label


def memory_order(train, seed):
    """For each label, the row numbers of its training photos in the order they are kept."""
    rng = np.random.default_rng(seed)
    return {label: rng.permutation(rows.index.to_numpy()).tolist()
            for label, rows in train.groupby("label")}


def cache_path(args):
    key = {"clip": common.CLIP_NAME, "splits": tracking.splits_md5(args.splits),
           "synthetic": tracking.synthetic_md5(args.synthetic_dir), "per_class": args.per_class,
           "memory_seed": args.memory_seed, "version": 1}
    digest = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return args.cache_dir / f"features_{digest}.pt"


def load_features(args):
    """CLIP features of every image the methods use, computed once and cached."""
    path = cache_path(args)
    if path.exists():
        print(f"Using cached features {path}")
        return torch.load(path, map_location="cpu", weights_only=False), path
    model, preprocess = common.load_clip(args.device)
    classes = common.load_classes(args.splits)
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), args.device)
    clf = common.Classifier(model.visual, head)
    train = pd.read_csv(args.splits / "train.csv")
    order = memory_order(train, args.memory_seed)
    first = [order[label][0] for label in sorted(order)]
    sets = {
        "train": common.SplitDataset(args.splits / "train.csv", preprocess),
        "val": common.SplitDataset(args.splits / "val.csv", preprocess),
        "test": common.SplitDataset(args.splits / "test.csv", preprocess),
        "synthetic": common.synthetic_dataset(args.synthetic_dir, classes, preprocess),
        "aug1": AugmentedPhotos(train.loc[first, "path"].tolist(), train.loc[first, "label"].tolist(),
                                args.per_class, preprocess, args.memory_seed),
    }
    feats = {}
    for name, dataset in sets.items():
        start = time.perf_counter()
        x, y = common.extract_features(clf, dataset, args)
        feats[name] = (x.float().cpu(), y.cpu())
        print(f"  features of {name}: {len(dataset)} images, {time.perf_counter() - start:.0f} s")
    data = {"features": feats, "classes": classes,
            "head_weight": head.weight.detach().cpu(), "head_bias": head.bias.detach().cpu(),
            "photo_bytes": [Path(p).stat().st_size for p in train["path"]],
            "memory_order": order}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data, path


# ---------------------------------------------------------------- training on features

def new_head(data, device):
    head = nn.Linear(data["head_weight"].shape[1], data["head_weight"].shape[0]).to(device)
    with torch.no_grad():
        head.weight.copy_(data["head_weight"])
        head.bias.copy_(data["head_bias"])
    return head


def masked(logits, active):
    return logits.masked_fill(~active, -1e4)


def batches(sources, device):
    """Endless batches: `size` items from each (x, y, size, ...) source, every item once per pass."""
    cyclers = [(s[0], s[1], common.IndexCycler(len(s[0]), s[2], device)) for s in sources]
    while True:
        picks = [(x[i], y[i]) for x, y, cycler in cyclers for i in [cycler.next()]]
        yield torch.cat([p[0] for p in picks]), torch.cat([p[1] for p in picks])


def train_head(head, sources, active, args, distill=None):
    """Fixed number of steps, final weights kept: in continual learning the old species'
    validation photos are gone too, so there is nothing fair to pick a checkpoint on.

    sources: (x, y, batch size, loss share) each; the loss is the sum of each source's mean
    cross-entropy times its share, so what is kept of the old species counts for half in every
    method however its batch is made up.
    distill: optional (x, teacher_logits, share): a batch of those images per step whose
    predicted distribution must match the teacher's (soft targets, as in iCaRL and GIFT). The
    teacher only knows the old species, so it also teaches that these images aren't new ones."""
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    stream = batches(sources, args.device)
    sizes, shares = [s[2] for s in sources], [s[3] for s in sources]
    kd_stream = batches([(distill[0], distill[1], args.batch)], args.device) if distill else None
    temp = args.kd_temperature
    head.train()
    for _ in range(args.steps):
        x, y = next(stream)
        logits = masked(head(x), active)
        loss = sum(w * F.cross_entropy(part, target)
                   for w, part, target in zip(shares, logits.split(sizes), y.split(sizes)))
        if distill:
            xk, teacher = next(kd_stream)
            loss = loss + distill[2] * temp ** 2 * F.kl_div(
                F.log_softmax(masked(head(xk), active) / temp, -1), F.softmax(teacher / temp, -1),
                reduction="batchmean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    head.eval()
    return head


def train_module(module, x, y, steps, lr, loss_fn, device, batch=64):
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=1e-4)
    stream = batches([(x, y, min(batch, len(x)))], device)
    module.train()
    for _ in range(steps):
        xb, yb = next(stream)
        loss = loss_fn(module(xb), yb, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    module.eval()
    return module


def class_stats(x, y, classes):
    """Per-species mean and per-dimension spread (shrunk towards the average spread, since
    16 photos can't pin down 512 variances)."""
    means = torch.stack([x[y == c].mean(0) for c in classes])
    var = torch.stack([x[y == c].var(0, unbiased=True) for c in classes])
    var = 0.5 * var + 0.5 * var.mean() + 1e-6
    return means, var


def sample_stats(means, var, classes, per_class, device, generator):
    x = means.repeat_interleave(per_class, 0)
    x = x + var.sqrt().repeat_interleave(per_class, 0) * torch.randn(x.shape, generator=generator).to(device)
    y = torch.tensor(classes, device=device).repeat_interleave(per_class)
    return F.normalize(x, dim=-1), y


def log_likelihood(x, means, var):
    """Diagonal Gaussian log-likelihood of each row of x under each species: (n, species)."""
    diff = x[:, None, :] - means[None]
    return -0.5 * ((diff ** 2) / var[None] + var.log()[None]).sum(-1)


# ---------------------------------------------------------------- evaluation

def scores(pred, y, stage_of, stage_pred=None):
    """Accuracy overall, on old species (earlier stages) and new (last stage), macro F1 and
    how often the right stage is picked (by default, the stage of the predicted species)."""
    pred, y, stage_of = pred.cpu().numpy(), y.cpu().numpy(), stage_of.cpu().numpy()
    true_stage = stage_of[y]
    is_old = true_stage < stage_of.max()
    stage_pred = stage_of[pred] if stage_pred is None else stage_pred.cpu().numpy()
    return {"accuracy": float((pred == y).mean()),
            "accuracy_old": float((pred[is_old] == y[is_old]).mean()),
            "accuracy_new": float((pred[~is_old] == y[~is_old]).mean()),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "stage_accuracy": float((stage_pred == true_stage).mean())}


# ---------------------------------------------------------------- one split and seed

def run_split(data, split, seed, args, lora_bytes):
    """Every method on one random division of the species into --stages stages."""
    device, b, n_stages = args.device, args.batch, args.stages
    n_classes = len(data["classes"])
    order = np.random.default_rng(10_000 + split).permutation(n_classes)
    groups = [sorted(g.tolist()) for g in np.array_split(order, n_stages)]
    stage_of = torch.empty(n_classes, dtype=torch.long, device=device)
    for t, group in enumerate(groups):
        stage_of[torch.tensor(group, device=device)] = t
    seen = [stage_of <= t for t in range(n_stages)]      # species known after stage t
    only = [stage_of == t for t in range(n_stages)]      # species of stage t

    f = {name: (x.to(device), y.to(device)) for name, (x, y) in data["features"].items()}

    def part(name, mask_of_class):
        x, y = f[name]
        keep = mask_of_class[y]
        return x[keep], y[keep]

    test_x, test_y = f["test"]
    test_stage = stage_of[test_y]
    text = F.normalize(data["head_weight"].to(device), dim=-1)
    # Generator storage: one LoRA per earlier stage (as LoRA-Loop keeps them). Ours covers all species.
    gen_bytes = lora_bytes * (n_stages - 1)
    rows = []

    def seeded():
        torch.manual_seed(1_000 * split + seed)
        return torch.Generator().manual_seed(1_000 * split + seed)

    def record(method, pred, kept_bytes, seconds, stage_pred=None, learned=None):
        """learned: accuracy on each earlier stage's species right after that stage, for forgetting."""
        row = {"method": method, "split": split, "seed": seed, "stages": n_stages,
               **scores(pred, test_y, stage_of, stage_pred), "kept_bytes": kept_bytes, "train_seconds": seconds}
        if learned is not None:
            row["learned"] = learned  # turned into forgetting at the end of run_split
        row["old_classes"] = " ".join(map(str, sum(groups[:-1], [])))
        rows.append(row)

    @torch.no_grad()
    def accuracy_on_stage(head, t):
        """Accuracy on stage t's species, choosing among the species known so far."""
        mask = test_stage == t
        return float((masked(head(test_x[mask]), seen[t]).argmax(-1) == test_y[mask]).float().mean())

    # What a method keeps, as the old part of each batch: (x, y) of the species before stage t.
    photo_bytes = data["photo_bytes"]
    kept_rows = lambda classes, k: [i for c in classes for i in data["memory_order"][c][:k]]  # noqa: E731
    stats = {}  # per species: feature mean and spread, from its photos while they were there
    for group in groups:
        m, v = class_stats(*part("train", torch.isin(torch.arange(n_classes, device=device),
                                                       torch.tensor(group, device=device))), group)
        for i, c in enumerate(group):
            stats[c] = (m[i], v[i])
    stats_bytes = lambda classes: 2 * len(classes) * f["train"][0].shape[1] * BYTES_PER_FLOAT  # noqa: E731

    def real_memory(k):
        def memory(t, generator):
            idx = torch.tensor(kept_rows(sum(groups[:t], []), k), device=device)
            return [(f["train"][0][idx], f["train"][1][idx], b, 0.5)]
        old = sum(groups[:-1], [])
        return memory, sum(photo_bytes[i] for i in kept_rows(old, k))

    def aug_memory(t, generator):
        return [(*part("aug1", stage_of < t), b, 0.5)]

    def stats_memory(t, generator):
        old = sum(groups[:t], [])
        means = torch.stack([stats[c][0] for c in old])
        var = torch.stack([stats[c][1] for c in old])
        return [(*sample_stats(means, var, old, args.per_class, device, generator), b, 0.5)]

    def synth_memory(include_new, select=None):
        def memory(t, generator):
            old_x, old_y = part("synthetic", stage_of < t)
            new_x, new_y = part("synthetic", only[t])
            if select is not None:
                old_x, old_y = select(old_x, old_y)
                new_x, new_y = select(new_x, new_y)
            parts = [(old_x, old_y, b, 0.5)]
            if include_new:  # June's DataDream images too, so "synthetic" can't stand for "old"
                parts.append((new_x, new_y, b, 0.25))
            return parts
        return memory

    def most_confident(x, y):
        conf = (x * text[y]).sum(-1)
        keep = torch.cat([torch.nonzero(y == c).squeeze(1)[conf[y == c].argsort(descending=True)[:args.top_k]]
                          for c in y.unique()])
        return x[keep], y[keep]

    def run_head(method, memory, kept_bytes, distill=False):
        """Train one head through all stages; from stage 2 on, each batch adds what was kept."""
        head, learned, start = None, [], time.perf_counter()
        for t in range(n_stages):
            generator = seeded()
            fresh = new_head(data, device)  # carries on from the last stage's weights
            if head is not None:
                fresh.load_state_dict(head.state_dict())
            head = fresh
            new = part("train", only[t])
            kd = None
            if t == 0 or memory is None:
                sources = [(*new, b, 1.0)]
            else:
                kept = memory(t, generator)
                share_new = 1.0 - sum(s[3] for s in kept) - (0.5 if distill else 0.0)
                sources = [(*new, b, share_new)] + kept
                if distill:
                    old_x = part("synthetic", stage_of < t)[0]
                    with torch.no_grad():
                        kd = (old_x, masked(head(old_x), seen[t - 1]), 0.5)
            train_head(head, sources, seen[t], args, kd)
            if t < n_stages - 1:
                learned.append(accuracy_on_stage(head, t))
        with torch.no_grad():
            record(method, head(test_x).argmax(-1), kept_bytes, time.perf_counter() - start, learned=learned)

    with torch.no_grad():
        record("zeroshot", new_head(data, device)(test_x).argmax(-1), 0, 0.0)
    run_head("head_none", None, 0)
    memory, nbytes = real_memory(10 ** 6)
    run_head("head_real_all", memory, nbytes)
    for k in args.memory_k:
        memory, nbytes = real_memory(k)
        run_head(f"head_real_k{k}", memory, nbytes)
    run_head("head_aug1", aug_memory, real_memory(1)[1])
    old_all = sum(groups[:-1], [])
    run_head("head_stats", stats_memory, stats_bytes(old_all))
    with torch.no_grad():
        means = F.normalize(torch.stack([stats[c][0] for c in range(n_classes)]), dim=-1)
        record("prototype", (test_x @ means.T).argmax(-1), stats_bytes(old_all) // 2, 0.0)
    run_head("head_synth", synth_memory(True), gen_bytes)
    run_head("head_synth_oldonly", synth_memory(False), gen_bytes)
    run_head("head_synth_top", synth_memory(True, most_confident), gen_bytes)
    run_head("head_synth_distill", lambda t, g: synth_memory(True)(t, g)[1:], gen_bytes, distill=True)

    # Experts: one head per stage, each trained only on its own stage's photos (nothing shared,
    # so nothing is forgotten inside a head); the question is which head to trust for a photo.
    start = time.perf_counter()
    experts, expert_scores = [], []
    for t in range(n_stages):
        seeded()
        experts.append(train_head(new_head(data, device), [(*part("train", only[t]), b, 1.0)], only[t], args))
        with torch.no_grad():
            expert_scores.append(masked(experts[-1](test_x), only[t]))
    experts_seconds = time.perf_counter() - start
    stacked = torch.stack(expert_scores)                       # (stages, photos, species)
    within = stacked.argmax(-1)                                # each expert's pick

    def routed(method, stage_pick, kept_bytes, seconds):
        pick = within.gather(0, stage_pick[None]).squeeze(0)
        record(method, pick, kept_bytes, experts_seconds + seconds, stage_pred=stage_pick)

    with torch.no_grad():
        concat = stacked.max(0).values  # each species scored by its own stage's expert
        record("experts_concat", concat.argmax(-1), 0, experts_seconds)
    routed("experts_router_oracle", test_stage, 0, 0.0)

    # Free: the stage of the species whose name CLIP's text encoder matches best (nothing kept).
    with torch.no_grad():
        routed("experts_router_text", stage_of[new_head(data, device)(test_x).argmax(-1)], 0, 0.0)

    # Autoencoder per stage, trained on its own stage's photos only (MoE-Adapter's DDAS).
    errors, ae_bytes, start = [], 0, time.perf_counter()
    for t in range(n_stages):
        xs, ys = part("train", only[t])
        seeded()
        ae = nn.Sequential(nn.Linear(xs.shape[1], 64), nn.ReLU(), nn.Linear(64, xs.shape[1])).to(device)
        train_module(ae, xs, ys, args.router_steps, 1e-3, lambda out, _, xb: F.mse_loss(out, xb), device)
        with torch.no_grad():
            errors.append(((ae(test_x) - test_x) ** 2).sum(-1))
        ae_bytes = sum(p.numel() for p in ae.parameters()) * BYTES_PER_FLOAT
    routed("experts_router_ae", torch.stack(errors).argmin(0), ae_bytes * (n_stages - 1),
           time.perf_counter() - start)

    with torch.no_grad():
        ll = []
        for group in groups:
            means = torch.stack([stats[c][0] for c in group])
            var = torch.stack([stats[c][1] for c in group])
            ll.append(log_likelihood(test_x, means, var).max(-1).values)
        routed("experts_router_stats", torch.stack(ll).argmax(0), stats_bytes(old_all), 0.0)

    # Stage classifier trained on DataDream images of every stage (synthetic only, so it
    # can't learn "real photo = latest stage").
    syn_x, syn_y = f["synthetic"]
    seeded()
    start = time.perf_counter()
    router = nn.Linear(test_x.shape[1], n_stages).to(device)
    train_module(router, syn_x, stage_of[syn_y], args.router_steps, 1e-2,
                 lambda out, yb, _: F.cross_entropy(out * 30, yb), device)
    with torch.no_grad():
        routed("experts_router_synth", (router(test_x) * 30).argmax(-1), gen_bytes, time.perf_counter() - start)

    # Rescale each expert's scores (scale and offset) on DataDream images of every stage.
    seeded()
    start = time.perf_counter()
    calib = nn.Parameter(torch.tensor([1.0, 0.0] * n_stages, device=device))
    opt = torch.optim.Adam([calib], lr=1e-2)
    with torch.no_grad():
        syn_scores = torch.stack([masked(e(syn_x), only[t]) for t, e in enumerate(experts)])

    def calibrated(s):
        scaled = s * calib[0::2, None, None] + calib[1::2, None, None]
        return torch.stack([torch.where(only[t], scaled[t], torch.full_like(scaled[t], -1e4))
                            for t in range(n_stages)]).max(0).values

    for _ in range(args.router_steps):
        loss = F.cross_entropy(calibrated(syn_scores), syn_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        record("experts_calib_synth", calibrated(stacked).argmax(-1), gen_bytes,
               experts_seconds + time.perf_counter() - start)

    # Methods that don't train stage by stage: forgetting against what was known when each
    # stage was learned (head_none's accuracies, the same as every head's for stage 1).
    learned = next(r["learned"] for r in rows if r["method"] == "head_none")
    for row in rows:
        learned_here = row.pop("learned", learned)
        row["accuracy_old_when_learned"] = float(np.mean(learned_here))
        row["accuracy_old_after_stage1"] = learned_here[0]
        row["forgetting"] = row["accuracy_old_when_learned"] - row["accuracy_old"]
    return rows


def main(argv=None):
    args = parse_args(argv)
    data, cache = load_features(args)
    lora_bytes = args.lora.stat().st_size if args.lora.exists() else float("nan")
    if not args.lora.exists():
        print(f"No LoRA at {args.lora}: the generator's size is left blank")
    rows = []
    for split in range(args.splits_n):
        for seed in range(args.seeds):
            print(f"== split {split}, seed {seed}")
            rows += run_split(data, split, seed, args, lora_bytes)

    args.out.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(args.out / "frozen_runs.csv", index=False)
    metrics = ["accuracy", "accuracy_old", "accuracy_new", "accuracy_old_when_learned", "forgetting",
               "stage_accuracy", "macro_f1",
               "kept_bytes", "train_seconds"]
    summary = runs.groupby("method", sort=False)[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "runs", runs.groupby("method", sort=False).size())
    summary.to_csv(args.out / "frozen_summary.csv")
    args.seed = list(range(args.seeds))  # provenance() records a seed; here there are several
    info = {**tracking.provenance(args, args.synthetic_dir), "features_cache": str(cache),
            "lora_bytes": lora_bytes, "n_classes": len(data["classes"])}
    (args.out / "frozen_run_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")

    show = summary[["accuracy_mean", "accuracy_std", "accuracy_old_mean", "accuracy_new_mean",
                    "forgetting_mean", "stage_accuracy_mean", "kept_bytes_mean"]].copy()
    show.iloc[:, :6] *= 100
    show["kept_MB"] = show.pop("kept_bytes_mean") / 1e6
    print(show.round(1).to_string())
    print(f"Wrote {args.out / 'frozen_runs.csv'} and {args.out / 'frozen_summary.csv'}")


if __name__ == "__main__":
    main()
