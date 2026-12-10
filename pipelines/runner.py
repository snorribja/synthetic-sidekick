"""Runs one scenario: train the main model, optionally train a helper, then evaluate on real test images.

Order of work, as in the proposal:
1. Any training of the main model (final layer or full fine-tune).
2. Freeze the main model. If the scenario has a helper, train it on the main
   model's image features, then choose the helper's weight in the probability
   average on the real validation set.
3. Evaluate on the real 2023 test images.
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from pipelines import common


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    main: str                 # "zeroshot", "linear" (frozen backbone, final layer) or "finetune" (full)
    main_data: tuple = ()     # data the main model trains on: "real" and/or "synthetic"
    helper_data: tuple = ()   # data the helper trains on; empty means no helper


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=Path, default=Path("data/splits"), help="Output of prepare_splits.py")
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"),
                   help="DataDream images as <species>/<image>")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=64, help="Image batch size")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--feature-batch-size", type=int, default=256, help="Batch size when training on features")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="For the final layer and helper")
    p.add_argument("--linear-epochs", type=int, default=100)
    p.add_argument("--linear-lr", type=float, default=1e-3)
    p.add_argument("--helper-epochs", type=int, default=100)
    p.add_argument("--helper-lr", type=float, default=1e-3)
    p.add_argument("--ft-epochs", type=int, default=10)
    p.add_argument("--ft-lr", type=float, default=1e-5)
    p.add_argument("--ft-weight-decay", type=float, default=0.1)
    return p.parse_args(argv)


def run(scenario, args):
    print(f"== {scenario.name}: {scenario.description}")
    common.seed_everything(args.seed)
    device = args.device

    model, preprocess = common.load_clip(device)
    classes = common.load_classes(args.splits)
    clf = common.Classifier(model.visual, common.zeroshot_head(model, classes, device))
    del model  # the text encoder is only needed for the zero-shot head
    if device == "cuda":
        torch.cuda.empty_cache()

    data = {"real": common.SplitDataset(args.splits / "train.csv", preprocess)}
    if "synthetic" in scenario.main_data + scenario.helper_data:
        data["synthetic"] = common.synthetic_dataset(args.synthetic_dir, classes, preprocess)
    val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)

    result = {**asdict(scenario), "n_classes": len(classes),
              **{f"n_{source}_train": len(images) for source, images in data.items()}}

    common.reset_peak_memory(device)
    common.sync(device)
    start = time.perf_counter()

    # 1. Main model.
    if scenario.main == "finetune":
        clf.requires_grad_(True)
        common.finetune(clf, ConcatDataset([data[s] for s in scenario.main_data]), val_set, args)
    clf.requires_grad_(False)
    clf.eval()

    # The encoder is frozen from here on, so each source's features are computed once.
    cache = {}

    def features(*sources):
        for source in sources:
            if source not in cache:
                cache[source] = common.extract_features(clf, val_set if source == "val" else data[source], args)
        return tuple(torch.cat(parts) for parts in zip(*(cache[s] for s in sources)))

    if scenario.main == "linear":
        clf.head.requires_grad_(True)
        common.train_on_features(clf.head, features(*scenario.main_data), features("val"),
                                 args, args.linear_epochs, args.linear_lr)
        clf.head.requires_grad_(False)
    result["main_val_accuracy"] = common.feature_accuracy(clf.head, features("val"))

    # 2. Helper on the frozen main model's features.
    helper, weight = None, 0.0
    if scenario.helper_data:
        helper = common.make_helper(clf.head.in_features, len(classes)).to(device)
        result["helper_val_accuracy"] = common.train_on_features(
            helper, features(*scenario.helper_data), features("val"), args, args.helper_epochs, args.helper_lr)
        helper.requires_grad_(False)
        weight, result["combined_val_accuracy"] = common.choose_weight(clf.head, helper, features("val"))
    result["helper_weight"] = weight

    common.sync(device)
    result["train_seconds"] = time.perf_counter() - start
    result["train_peak_gpu_mb"] = common.peak_memory_mb(device)

    # 3. Real test images.
    result.update(common.evaluate(clf, helper, weight, test_set, args))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{scenario.name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main(scenario, argv=None):
    run(scenario, parse_args(argv))
