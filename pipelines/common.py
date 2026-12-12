"""Data, models, training and evaluation shared by every scenario."""
import random
import time
from contextlib import nullcontext

import clip
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.datasets import ImageFolder

CLIP_NAME = "ViT-B/16"
CLIP_DIR = "models/clip"
DEFAULT_PROMPT = "a photo of {}."


# ---------------------------------------------------------------- setup

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast(device):
    """bf16 mixed precision on GPUs that support it, full precision elsewhere."""
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def reset_peak_memory(device):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb(device):
    return torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None


# ---------------------------------------------------------------- data

class SplitDataset(Dataset):
    """Real images listed in a split CSV written by prepare_splits.py."""

    def __init__(self, csv_path, transform):
        rows = pd.read_csv(csv_path)
        self.paths = rows["path"].tolist()
        self.labels = rows["label"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), self.labels[i]


def load_classes(split_dir):
    return pd.read_csv(split_dir / "classes.csv").sort_values("label")["name"].tolist()


def load_prompt(split_dir):
    """The prompt saved by prepare_splits.py, e.g. "a fungus photo of a {}", which is DataDream's wording."""
    path = split_dir / "prompt.txt"
    return path.read_text().strip() if path.exists() else DEFAULT_PROMPT


def _class_key(name):
    return name.replace("_", " ").strip().lower()


def synthetic_dataset(synthetic_dir, classes, transform, per_class=None):
    """Generated images stored as <synthetic_dir>/<species>/<image>, labelled like the real splits.

    per_class keeps only the first that many images of each species (in file-name order, so the
    same images every time): the smaller sets are subsets of the larger ones."""
    images = ImageFolder(synthetic_dir, transform=transform)
    index = {_class_key(name): i for i, name in enumerate(classes)}
    unknown = sorted(name for name in images.classes if _class_key(name) not in index)
    if unknown:
        raise ValueError(f"Synthetic classes missing from the real splits: {unknown}")
    images.target_transform = [index[_class_key(name)] for name in images.classes].__getitem__
    if per_class is not None:
        kept, seen = [], {}
        for path, folder in images.samples:  # ImageFolder sorts by folder, then file name
            seen[folder] = seen.get(folder, 0) + 1
            if seen[folder] <= per_class:
                kept.append((path, folder))
        short = {images.classes[f]: n for f, n in seen.items() if n < per_class}
        if short:
            raise ValueError(f"Fewer than {per_class} images for {short}")
        images.samples = images.imgs = kept
        images.targets = [folder for _, folder in kept]
    return images


def make_loader(dataset, args):
    return DataLoader(dataset, batch_size=args.eval_batch_size,
                      num_workers=args.num_workers, pin_memory=args.device == "cuda")


# ---------------------------------------------------------------- models

def load_clip(device):
    model, preprocess = clip.load(CLIP_NAME, device=device, jit=False, download_root=CLIP_DIR)
    return model.float(), preprocess


@torch.no_grad()
def zeroshot_head(model, classes, prompt, device):
    """Linear layer whose weights are CLIP's text embeddings of the class prompts."""
    # Class names are used exactly as written, the same way DataDream writes them into its prompts.
    tokens = clip.tokenize([prompt.format(name) for name in classes]).to(device)
    text = F.normalize(model.encode_text(tokens).float(), dim=-1)
    head = nn.Linear(text.shape[1], len(classes))
    head.weight.copy_(text * model.logit_scale.exp())
    head.bias.zero_()
    return head.to(device)


class Classifier(nn.Module):
    """The main model: CLIP image encoder followed by a linear head on normalised features."""

    def __init__(self, encoder, head):
        super().__init__()
        self.encoder = encoder
        self.head = head

    def features(self, images):
        return F.normalize(self.encoder(images).float(), dim=-1)

    def forward(self, images):
        return self.head(self.features(images))


def make_helper(feature_dim, n_classes, hidden=256):
    """The helper: a small MLP on CLIP image features."""
    return nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))


def _snapshot(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


# ---------------------------------------------------------------- training
#
# Training runs for a fixed number of steps, not epochs, so scenarios that add
# synthetic data do not get extra updates. Each step's batch is built from
# separate per-source batches (e.g. 32 real + 32 synthetic), so the real part of
# every batch is the same whether or not synthetic data is added. Within a
# source, every image is used once before any is reused.

@torch.no_grad()
def extract_features(clf, dataset, args):
    """Normalised image features of a whole dataset, kept on the device."""
    clf.eval()
    feats, labels = [], []
    for images, y in make_loader(dataset, args):
        with autocast(args.device):
            feats.append(clf.features(images.to(args.device)))
        labels.append(y)
    return torch.cat(feats), torch.cat(labels).to(args.device)


@torch.no_grad()
def feature_accuracy(module, feats):
    module.eval()
    x, y = feats
    return (module(x).argmax(-1) == y).float().mean().item()


@torch.no_grad()
def image_accuracy(clf, dataset, args):
    clf.eval()
    correct = 0
    for images, y in make_loader(dataset, args):
        with autocast(args.device):
            correct += (clf(images.to(args.device)).argmax(-1).cpu() == y).sum().item()
    return correct / len(dataset)


class IndexCycler:
    """Endless fixed-size batches of indices 0..n-1, reshuffled after each full pass."""

    def __init__(self, n, batch_size, device):
        self.n, self.batch_size, self.device = n, batch_size, device
        self.order, self.pos = torch.randperm(n, device=device), 0

    def next(self):
        parts, need = [], self.batch_size
        while need:
            if self.pos == self.n:
                self.order, self.pos = torch.randperm(self.n, device=self.device), 0
            part = self.order[self.pos:self.pos + need]
            parts.append(part)
            self.pos += len(part)
            need -= len(part)
        return torch.cat(parts)


def train_for_steps(model, batches, loss_fn, val_fn, steps, lr, weight_decay, eval_every, name):
    """AdamW with a cosine schedule for `steps` updates. Validation accuracy is checked
    before training and every `eval_every` steps; the best checkpoint is restored.
    Returns the best accuracy, its step and the whole validation curve."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    acc = val_fn()
    best_acc, best_step, best_state, curve = acc, 0, _snapshot(model), [(0, acc)]
    for step in range(1, steps + 1):
        model.train()
        loss = loss_fn(next(batches))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            acc = val_fn()
            curve.append((step, acc))
            if acc > best_acc:
                best_acc, best_step, best_state = acc, step, _snapshot(model)
            print(f"  {name} step {step}/{steps}: val accuracy {acc:.4f}")
    model.load_state_dict(best_state)
    return {"best_val_accuracy": best_acc, "best_step": best_step, "val_curve": curve}


def mixed_loss(logits, y, sizes, weights):
    """Cross-entropy of a batch made of per-source parts of the given sizes.

    weights None: the plain mean over the whole batch, so each source counts in proportion
    to its batch size (32 real + 32 synthetic gives each half). Otherwise one weight per
    source: the loss is the sum over sources of weight × that source's mean loss."""
    if weights is None:
        return F.cross_entropy(logits, y)
    losses = [F.cross_entropy(part, target) for part, target in zip(logits.split(sizes), y.split(sizes))]
    return sum(w * loss for w, loss in zip(weights, losses))


def train_on_features(module, sources, val, steps, lr, args, name, weights=None):
    """Train a head or helper on precomputed features.

    sources: list of ((features, labels), batch_size), one per data source.
    weights: optional loss weight per source (see mixed_loss)."""
    cyclers = [(x, y, IndexCycler(len(x), batch_size, x.device)) for (x, y), batch_size in sources]
    sizes = [batch_size for _, batch_size in sources]

    def batches():
        while True:
            picks = [(x[idx], y[idx]) for x, y, cycler in cyclers for idx in [cycler.next()]]
            yield torch.cat([p[0] for p in picks]), torch.cat([p[1] for p in picks])

    def loss_fn(batch):
        x, y = batch
        return mixed_loss(module(x), y, sizes, weights)

    return train_for_steps(module, batches(), loss_fn, lambda: feature_accuracy(module, val),
                           steps, lr, args.weight_decay, args.eval_every, name)


def finetune(clf, sources, val_set, args, weights=None):
    """Full fine-tuning of encoder and head.

    sources: list of (dataset, batch_size), one per data source.
    weights: optional loss weight per source (see mixed_loss)."""
    sizes = [batch_size for _, batch_size in sources]
    loaders = [DataLoader(dataset, batch_size=batch_size, drop_last=True,
                          sampler=RandomSampler(dataset, num_samples=args.ft_steps * batch_size),
                          num_workers=args.num_workers, pin_memory=args.device == "cuda")
               for dataset, batch_size in sources]

    def batches():
        for parts in zip(*loaders):
            yield torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    def loss_fn(batch):
        images, y = batch
        with autocast(args.device):
            logits = clf(images.to(args.device))
        return mixed_loss(logits.float(), y.to(args.device), sizes, weights)

    return train_for_steps(clf, batches(), loss_fn, lambda: image_accuracy(clf, val_set, args),
                           args.ft_steps, args.ft_lr, args.ft_weight_decay, args.eval_every, "fine-tune")


# ---------------------------------------------------------------- combining and evaluation

def combine(main_probs, helper_probs, weight):
    return (1 - weight) * main_probs + weight * helper_probs


@torch.no_grad()
def choose_weight(head, helper, val, steps=21):
    """Pick the helper's weight in the probability average by real val accuracy (ties go to less helper)."""
    head.eval()
    helper.eval()
    x, y = val
    main_probs, helper_probs = head(x).softmax(-1), helper(x).softmax(-1)
    best_weight, best_acc = 0.0, -1.0
    for weight in torch.linspace(0, 1, steps).tolist():
        acc = (combine(main_probs, helper_probs, weight).argmax(-1) == y).float().mean().item()
        if acc > best_acc:
            best_weight, best_acc = weight, acc
    return best_weight, best_acc


def calibration_error(confidence, correct, bins=15):
    """Expected calibration error: the gap between confidence and accuracy, averaged over
    equal-width confidence bins and weighted by how many predictions fall in each."""
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            total += inside.mean() * abs(confidence[inside].mean() - correct[inside].mean())
    return float(total)


@torch.no_grad()
def evaluate(clf, helper, weight, dataset, args):
    """Accuracy, macro F1, calibration, per-class accuracy, inference latency and peak memory
    on real images, end to end. Also returns every prediction, for later analysis."""
    clf.eval()
    if helper is not None:
        helper.eval()
    reset_peak_memory(args.device)
    preds, labels, confidences, true_probs, seconds = [], [], [], [], 0.0
    for images, y in make_loader(dataset, args):
        images = images.to(args.device)
        sync(args.device)
        start = time.perf_counter()
        with autocast(args.device):
            feats = clf.features(images)
        probs = clf.head(feats).softmax(-1)
        if helper is not None:
            probs = combine(probs, helper(feats).softmax(-1), weight)
        pred = probs.argmax(-1)
        sync(args.device)
        seconds += time.perf_counter() - start
        preds.append(pred.cpu())
        labels.append(y)
        probs = probs.float().cpu()
        confidences.append(probs.max(-1).values)
        true_probs.append(probs.gather(1, y.view(-1, 1)).squeeze(1))
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    confidences, true_probs = torch.cat(confidences).numpy(), torch.cat(true_probs).numpy()
    correct = (preds == labels).astype(float)
    n_classes = clf.head.out_features
    return {
        "test_accuracy": float(correct.mean()),
        "test_macro_f1": float(f1_score(labels, preds, average="macro")),
        "test_ece": calibration_error(confidences, correct),
        "test_nll": float(-np.log(np.clip(true_probs, 1e-12, None)).mean()),
        "test_per_class_accuracy": [float(correct[labels == c].mean()) if (labels == c).any() else None
                                    for c in range(n_classes)],
        "test_predictions": preds.tolist(),
        "inference_ms_per_image": 1000 * seconds / len(labels),
        "inference_peak_gpu_mb": peak_memory_mb(args.device),
    }
