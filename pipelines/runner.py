"""Runs one scenario: train the main model, optionally train a helper, then evaluate on real test images.

Order of work, as in the proposal:
1. Any training of the main model (final layer or full fine-tune).
2. Freeze the main model. If the scenario has a helper, train it on the main
   model's image features, then choose the helper's weight in the probability
   average on the real validation set.
3. Evaluate on the real test images.

Training length is a fixed number of steps per model type, and every batch has
--real-batch real images plus, when the model uses synthetic data,
--synthetic-batch synthetic images. Pick the step counts with
`python -m pipelines.run_all --pilot`.
"""
import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from pipelines import common, tracking


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    main: str                 # "zeroshot", "linear" (frozen backbone, final layer) or "finetune" (full)
    main_data: tuple = ()     # data the main model trains on: "real" and/or "synthetic"
    helper_data: tuple = ()   # data the helper trains on; empty means no helper
    synthetic_set: str = "datadream"  # "datadream" (--synthetic-dir) or "plain" (--plain-synthetic-dir)
    real_set: str = "base"    # "base" (train.csv in --splits) or "extended" (train.csv in --extended-splits)
    controls: tuple = ()      # for controls: the scenarios this one is compared with


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=Path, default=Path("data/splits"), help="Output of prepare_splits.py")
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"),
                   help="DataDream images as <class>/<image>")
    p.add_argument("--plain-synthetic-dir", type=Path, default=Path("data/synthetic_plain"),
                   help="Images from Stable Diffusion without DataDream (controls 2B, 3B)")
    p.add_argument("--extended-splits", type=Path, default=Path("data/splits_real64"),
                   help="Output of extend_real.py: more real training images per class (controls 1K, 4K)")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--seed", type=int, default=0, help="Training seed (init, batch order); not the data split")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64, help="Batch size for feature extraction and evaluation")
    p.add_argument("--real-batch", type=int, default=32, help="Real images in every training batch")
    p.add_argument("--synthetic-batch", type=int, default=32,
                   help="Synthetic images added to every training batch when a model uses synthetic data")
    p.add_argument("--eval-every", type=int, default=50, help="Check validation accuracy every this many steps")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="For the final layer and helper")
    p.add_argument("--linear-steps", type=int, default=2000)
    p.add_argument("--linear-lr", type=float, default=1e-3)
    p.add_argument("--helper-steps", type=int, default=2000)
    p.add_argument("--helper-lr", type=float, default=1e-3)
    p.add_argument("--ft-steps", type=int, default=1000)
    p.add_argument("--ft-lr", type=float, default=1e-5)
    p.add_argument("--ft-weight-decay", type=float, default=0.1)
    return p.parse_args(argv)


def data_sources(scenario, args):
    """The synthetic image folder (or None) and the extended splits folder (or None) a scenario reads."""
    synthetic = None
    if "synthetic" in scenario.main_data + scenario.helper_data:
        synthetic = args.plain_synthetic_dir if scenario.synthetic_set == "plain" else args.synthetic_dir
    return synthetic, args.extended_splits if scenario.real_set == "extended" else None


def run(scenario, args):
    print(f"== {scenario.name} (seed {args.seed}): {scenario.description}")
    common.seed_everything(args.seed)
    device = args.device

    model, preprocess = common.load_clip(device)
    classes = common.load_classes(args.splits)
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), device)
    clf = common.Classifier(model.visual, head)
    del model  # the text encoder is only needed for the zero-shot head
    if device == "cuda":
        torch.cuda.empty_cache()

    synthetic_dir, extended_splits = data_sources(scenario, args)
    real_dir = extended_splits or args.splits
    if extended_splits and common.load_classes(extended_splits) != classes:
        raise SystemExit(f"{extended_splits} has different classes from {args.splits}; rebuild it with extend_real.py")
    data = {"real": common.SplitDataset(real_dir / "train.csv", preprocess)}
    if synthetic_dir:
        data["synthetic"] = common.synthetic_dataset(synthetic_dir, classes, preprocess)
    val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)
    batch_size = {"real": args.real_batch, "synthetic": args.synthetic_batch}

    result = {**asdict(scenario), **tracking.provenance(args, synthetic_dir, extended_splits), "n_classes": len(classes),
              **{f"n_{source}_train": len(images) for source, images in data.items()}}

    common.reset_peak_memory(device)
    common.sync(device)
    start = time.perf_counter()

    # 1. Main model.
    if scenario.main == "finetune":
        clf.requires_grad_(True)
        trained = common.finetune(clf, [(data[s], batch_size[s]) for s in scenario.main_data], val_set, args)
        result.update({"main_best_step": trained["best_step"], "val_curve_main": trained["val_curve"]})
    clf.requires_grad_(False)
    clf.eval()

    # The encoder is frozen from here on, so each source's features are computed once.
    cache = {}

    def features(source):
        if source not in cache:
            cache[source] = common.extract_features(clf, val_set if source == "val" else data[source], args)
        return cache[source]

    if scenario.main == "linear":
        clf.head.requires_grad_(True)
        trained = common.train_on_features(clf.head, [(features(s), batch_size[s]) for s in scenario.main_data],
                                           features("val"), args.linear_steps, args.linear_lr, args, "final layer")
        clf.head.requires_grad_(False)
        result.update({"main_best_step": trained["best_step"], "val_curve_main": trained["val_curve"]})
    result["main_val_accuracy"] = common.feature_accuracy(clf.head, features("val"))

    # 2. Helper on the frozen main model's features.
    helper, weight = None, 0.0
    if scenario.helper_data:
        helper = common.make_helper(clf.head.in_features, len(classes)).to(device)
        trained = common.train_on_features(helper, [(features(s), batch_size[s]) for s in scenario.helper_data],
                                           features("val"), args.helper_steps, args.helper_lr, args, "helper")
        helper.requires_grad_(False)
        weight, result["combined_val_accuracy"] = common.choose_weight(clf.head, helper, features("val"))
        result.update({"helper_val_accuracy": trained["best_val_accuracy"], "helper_best_step": trained["best_step"],
                       "val_curve_helper": trained["val_curve"]})
    result["helper_weight"] = weight

    common.sync(device)
    result["train_seconds"] = time.perf_counter() - start
    result["train_peak_gpu_mb"] = common.peak_memory_mb(device)

    # 3. Real test images.
    result.update(common.evaluate(clf, helper, weight, test_set, args))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{scenario.name}_seed{args.seed}.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items() if not k.startswith("val_curve") and k != "settings"})
    return result


def main(scenario, argv=None):
    run(scenario, parse_args(argv))
