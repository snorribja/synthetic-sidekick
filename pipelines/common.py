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
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

CLIP_NAME = "ViT-B/16"
CLIP_DIR = "models/clip"
PROMPT = "a photo of {}, a type of fungus."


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
    return pd.read_csv(split_dir / "classes.csv").sort_values("label")["species"].tolist()


def _class_key(name):
    return name.replace("_", " ").strip().lower()


def synthetic_dataset(synthetic_dir, classes, transform):
    """Generated images stored as <synthetic_dir>/<species>/<image>, labelled like the real splits."""
    images = ImageFolder(synthetic_dir, transform=transform)
    index = {_class_key(name): i for i, name in enumerate(classes)}
    unknown = sorted(name for name in images.classes if _class_key(name) not in index)
    if unknown:
        raise ValueError(f"Synthetic classes missing from the real splits: {unknown}")
    images.target_transform = [index[_class_key(name)] for name in images.classes].__getitem__
    return images


def make_loader(dataset, args, shuffle=False):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, pin_memory=args.device == "cuda")


# ---------------------------------------------------------------- models

def load_clip(device):
    model, preprocess = clip.load(CLIP_NAME, device=device, jit=False, download_root=CLIP_DIR)
    return model.float(), preprocess


@torch.no_grad()
def zeroshot_head(model, classes, device):
    """Linear layer whose weights are CLIP's text embeddings of the class prompts."""
    tokens = clip.tokenize([PROMPT.format(name) for name in classes]).to(device)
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


def train_on_features(module, train, val, args, epochs, lr):
    """Train a head or helper on precomputed features; keep the epoch with the best val accuracy."""
    x, y = train
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=args.weight_decay)
    best_acc, best_state = -1.0, None
    for _ in range(epochs):
        module.train()
        for idx in torch.randperm(len(x), device=x.device).split(args.feature_batch_size):
            loss = F.cross_entropy(module(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc = feature_accuracy(module, val)
        if acc > best_acc:
            best_acc, best_state = acc, _snapshot(module)
    module.load_state_dict(best_state)
    return best_acc


@torch.no_grad()
def image_accuracy(clf, dataset, args):
    clf.eval()
    correct = 0
    for images, y in make_loader(dataset, args):
        with autocast(args.device):
            correct += (clf(images.to(args.device)).argmax(-1).cpu() == y).sum().item()
    return correct / len(dataset)


def finetune(clf, train_set, val_set, args):
    """Full fine-tuning of encoder and head; keep the epoch with the best val accuracy."""
    loader = make_loader(train_set, args, shuffle=True)
    opt = torch.optim.AdamW(clf.parameters(), lr=args.ft_lr, weight_decay=args.ft_weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.ft_epochs * len(loader))
    best_acc, best_state = -1.0, None
    for epoch in range(args.ft_epochs):
        clf.train()
        for images, y in loader:
            with autocast(args.device):
                loss = F.cross_entropy(clf(images.to(args.device)), y.to(args.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc = image_accuracy(clf, val_set, args)
        print(f"  fine-tune epoch {epoch + 1}/{args.ft_epochs}: val accuracy {acc:.4f}")
        if acc > best_acc:
            best_acc, best_state = acc, _snapshot(clf)
    clf.load_state_dict(best_state)
    return best_acc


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


@torch.no_grad()
def evaluate(clf, helper, weight, dataset, args):
    """Accuracy, macro F1, inference latency and peak memory on real images, end to end."""
    clf.eval()
    if helper is not None:
        helper.eval()
    reset_peak_memory(args.device)
    preds, labels, seconds = [], [], 0.0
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
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return {
        "test_accuracy": float((preds == labels).mean()),
        "test_macro_f1": float(f1_score(labels, preds, average="macro")),
        "inference_ms_per_image": 1000 * seconds / len(labels),
        "inference_peak_gpu_mb": peak_memory_mb(args.device),
    }
