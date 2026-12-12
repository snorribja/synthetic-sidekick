"""Count floating-point operations (FLOPs), so compute cost doesn't depend on the GPU.

FLOPs are counted with PyTorch's own counter (torch.utils.flop_counter), which
counts matrix multiplications, convolutions and attention: 2 FLOPs per
multiply-add, the usual convention. It skips element-wise work (activations,
normalisation, softmax, the optimizer), which is a few percent at most for
these models. Mixed precision doesn't change the count.

Each model's cost per image is measured once, on one image, before training.
A run's total is then that cost times the number of images it actually
processed: every model here does the same work for each image, so this is exact
and adds no overhead to training. Report FLOPs next to time and memory, not
instead of them: they leave out data loading and memory traffic.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode


@contextmanager
def counting():
    """Counts FLOPs done inside the block: `with counting() as c: ...`, then c.get_total_flops()."""
    with FlopCounterMode(display=False) as counter:
        yield counter


def count(fn):
    """FLOPs done while running fn()."""
    with counting() as counter:
        fn()
    return counter.get_total_flops()


def forward(module, x):
    """FLOPs of one forward pass on x, without gradients."""
    with torch.no_grad():
        return count(lambda: module(x))


def train_step(module, x):
    """FLOPs of a forward and backward pass on x through the module's trainable parameters
    (cross-entropy loss), as in one training step. Leaves the gradients cleared."""
    y = torch.zeros(len(x), dtype=torch.long, device=x.device)
    flops = count(lambda: F.cross_entropy(module(x), y).backward())
    module.zero_grad(set_to_none=True)
    return flops


def per_image(clf, device, finetune):
    """Per-image FLOPs of the main model, measured on one image (or one feature vector).

    encoder: image features (CLIP image encoder); head: the linear head on one feature vector;
    head_train: forward + backward of the head, as in final-layer training;
    finetune_train: forward + backward through encoder and head, as in full fine-tuning."""
    size = clf.encoder.input_resolution
    image = torch.zeros(1, 3, size, size, device=device)
    feature = torch.zeros(1, clf.head.in_features, device=device)
    costs = {"encoder": forward(clf.features, image), "head": forward(clf.head, feature)}

    trainable = [p.requires_grad for p in clf.parameters()]
    clf.requires_grad_(False)
    clf.head.requires_grad_(True)
    costs["head_train"] = train_step(clf.head, feature)
    if finetune:
        clf.requires_grad_(True)
        costs["finetune_train"] = train_step(clf, image)
    for p, flag in zip(clf.parameters(), trainable):
        p.requires_grad_(flag)
    return costs


def helper_per_image(helper, feature_dim, device):
    """Per-image FLOPs of the helper: forward (helper) and forward + backward (helper_train)."""
    feature = torch.zeros(1, feature_dim, device=device)
    trainable = [p.requires_grad for p in helper.parameters()]
    helper.requires_grad_(True)
    costs = {"helper": forward(helper, feature), "helper_train": train_step(helper, feature)}
    for p, flag in zip(helper.parameters(), trainable):
        p.requires_grad_(flag)
    return costs
