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

A fully fine-tuned main model is saved in --checkpoint-dir and reused by any later run
that would train exactly the same model: scenarios 4, 8 and 8C all fine-tune on the
real images alone, so with the same seed and settings only the first of them trains it.
The reusing run reports the original training's time, FLOPs and memory as its own, so
its costs are what it would have cost alone. --no-reuse-finetuned always retrains.

Data sources: "real", "synthetic" (the set named by the scenario's synthetic_set) and
"augmented" (always --augmented-dir), so one model can use augmented and DataDream images
together (2AS, 3AS, 5AS). Every non-real source adds --synthetic-batch images per step.
--synthetic-loss-weight sets how much the non-real images count in a mixed loss (default:
by batch size, i.e. half with 32 + 32); --synthetic-per-class uses a subset of the
synthetic set. Both are recorded in the result's settings; give each value its own --out-dir.
"""
import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from pipelines import common, flops, tracking


@dataclass(frozen=True)
class Scenario:
    name: str                 # e.g. "linear_real__helper_synth"; see pipelines/scenarios/__init__.py
    label: str                # "1"-"8" for the proposal's scenarios, or the control's label (e.g. "3C")
    description: str
    main: str                 # "zeroshot", "linear" (frozen backbone, final layer) or "finetune" (full)
    main_data: tuple = ()     # data the main model trains on: "real", "synthetic" and/or "augmented"
    helper_data: tuple = ()   # data the helper trains on; empty means no helper
    synthetic_set: str = "datadream"  # "datadream" (--synthetic-dir) or "augmented" (--augmented-dir)
    real_set: str = "base"    # "base" (train.csv in --splits) or "extended" (train.csv in --extended-splits)
    controls: tuple = ()      # for controls: the scenarios this one is compared with


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--splits", type=Path, default=Path("data/splits"), help="Output of prepare_splits.py")
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"),
                   help="DataDream images as <class>/<image>")
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"),
                   help="Augmented copies of the real training images, from make_augmented.py (2A, 5A, 7A, 3C, 8C)")
    p.add_argument("--extended-splits", type=Path, default=Path("data/splits_real64"),
                   help="Output of extend_real.py: more real training images per class (control 1K)")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/checkpoints"),
                   help="Fine-tuned main models, reused by runs that would train the same one")
    p.add_argument("--reuse-finetuned", action=argparse.BooleanOptionalAction, default=True,
                   help="Load a saved fine-tuned main model instead of retraining an identical one")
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
    p.add_argument("--synthetic-loss-weight", type=float, default=None,
                   help="Share of the loss given to the non-real images when a model mixes them with real ones "
                        "(e.g. 0.25: real 0.75, synthetic 0.25). Default: plain mean over the batch, "
                        "i.e. in proportion to the batch sizes")
    p.add_argument("--synthetic-per-class", type=int, default=None,
                   help="Use only the first N synthetic images per class (e.g. 50 or 100 of the 200)")
    args = p.parse_args(argv)
    if args.synthetic_loss_weight is not None and not 0 <= args.synthetic_loss_weight <= 1:
        p.error("--synthetic-loss-weight must be between 0 and 1")
    return args


NON_REAL = ("synthetic", "augmented")


def loss_weights(sources, args):
    """Loss weight per data source for --synthetic-loss-weight, or None for the plain batch mean.
    The real images get 1 - w; the non-real sources share w equally."""
    w = args.synthetic_loss_weight
    non_real = [s for s in sources if s in NON_REAL]
    if w is None or not non_real or len(non_real) == len(sources):
        return None
    return [w / len(non_real) if s in NON_REAL else (1 - w) / (len(sources) - len(non_real)) for s in sources]


def data_sources(scenario, args):
    """The synthetic image folder (or None) and the extended splits folder (or None) a scenario reads."""
    synthetic = None
    if "synthetic" in scenario.main_data + scenario.helper_data:
        synthetic = {"datadream": args.synthetic_dir, "augmented": args.augmented_dir}[scenario.synthetic_set]
    return synthetic, args.extended_splits if scenario.real_set == "extended" else None


def augmented_source(scenario, args):
    """--augmented-dir if the scenario uses "augmented" as a source of its own, else None."""
    return args.augmented_dir if "augmented" in scenario.main_data + scenario.helper_data else None


def finetune_checkpoint(scenario, args, synthetic_dir, extended_splits):
    """Where the fine-tuned main model for this scenario, seed and settings is saved.

    The file name is a fingerprint of everything the fine-tuning depends on: the code that
    trains, the real data, the synthetic data if the main model uses it, the seed and the
    settings. Scenarios whose main model trains on the same data share one file."""
    uses_synthetic = "synthetic" in scenario.main_data
    uses_augmented = "augmented" in scenario.main_data
    mixes = (uses_synthetic or uses_augmented) and "real" in scenario.main_data
    key = {
        "code": tracking._md5([Path(common.__file__).read_bytes(), Path(__file__).read_bytes()]),
        "main_data": sorted(scenario.main_data),
        "splits": tracking.splits_md5(args.splits),
        "extended_splits": tracking.splits_md5(extended_splits) if extended_splits else None,
        "synthetic": tracking.synthetic_md5(synthetic_dir) if uses_synthetic else None,
        "synthetic_set": scenario.synthetic_set if uses_synthetic else None,
        "settings": {k: getattr(args, k) for k in ("seed", "device", "real_batch", "ft_steps", "ft_lr",
                                                    "ft_weight_decay", "eval_every", "eval_batch_size")},
        "synthetic_batch": args.synthetic_batch if uses_synthetic or uses_augmented else None,
        "augmented": tracking.synthetic_md5(args.augmented_dir) if uses_augmented else None,
        "synthetic_per_class": args.synthetic_per_class if uses_synthetic else None,
        "synthetic_loss_weight": args.synthetic_loss_weight if mixes else None,
    }
    digest = hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    return args.checkpoint_dir / f"finetune_{'_'.join(scenario.main_data)}_seed{args.seed}_{digest}.pt"


def run(scenario, args):
    print(f"== {scenario.name} (seed {args.seed}): {scenario.description}")
    common.seed_everything(args.seed)
    device = args.device

    model, preprocess = common.load_clip(device)
    classes = common.load_classes(args.splits)
    with flops.counting() as counter:  # one text-encoder pass per class prompt
        head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), device)
    zeroshot_head_flops = counter.get_total_flops()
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
        data["synthetic"] = common.synthetic_dataset(synthetic_dir, classes, preprocess, args.synthetic_per_class)
    augmented_dir = augmented_source(scenario, args)
    if augmented_dir:
        data["augmented"] = common.synthetic_dataset(augmented_dir, classes, preprocess)
    val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)
    batch_size = {"real": args.real_batch, "synthetic": args.synthetic_batch, "augmented": args.synthetic_batch}
    n_val = len(val_set)

    result = {**asdict(scenario), **tracking.provenance(args, synthetic_dir, extended_splits),
              "augmented_md5": tracking.synthetic_md5(augmented_dir) if augmented_dir else None,
              "n_classes": len(classes),
              **{f"n_{source}_train": len(images) for source, images in data.items()}}

    # Compute cost. FLOPs per image of each part are measured once, before training (flops.py);
    # a run's FLOPs are those times the images each phase processes, added up as the phases run.
    unit = flops.per_image(clf, device, finetune=scenario.main == "finetune")
    cost = dict.fromkeys(("main_training", "feature_extraction", "helper_training", "validation"), 0)
    cost["zeroshot_head"] = zeroshot_head_flops
    seconds = dict.fromkeys(("main_training", "feature_extraction", "helper_training"), 0.0)

    @contextmanager
    def timed(phase):
        common.sync(device)
        begin = time.perf_counter()
        yield
        common.sync(device)
        seconds[phase] += time.perf_counter() - begin

    common.reset_peak_memory(device)
    common.sync(device)
    start = time.perf_counter()

    # 1. Main model. A fine-tuned one is loaded instead if an identical run already saved it.
    reused = None  # the saved record of the original fine-tuning, when its model is loaded
    load_seconds = 0.0
    if scenario.main == "finetune":
        checkpoint = finetune_checkpoint(scenario, args, synthetic_dir, extended_splits)
        result["main_checkpoint"] = str(checkpoint)
        if args.reuse_finetuned and checkpoint.exists():
            begin = time.perf_counter()
            saved = torch.load(checkpoint, map_location=device, weights_only=False)
            clf.load_state_dict(saved["state"])
            reused = saved["record"]
            load_seconds = time.perf_counter() - begin
            print(f"  reusing the fine-tuned main model from {checkpoint}")
            seconds["main_training"] = reused["seconds"]
            cost["main_training"] += reused["flops_main_training"]
            cost["validation"] += reused["flops_validation"]
            result.update({"main_best_step": reused["best_step"], "val_curve_main": reused["val_curve"]})
        else:
            clf.requires_grad_(True)
            with timed("main_training"):
                trained = common.finetune(clf, [(data[s], batch_size[s]) for s in scenario.main_data], val_set, args,
                                          loss_weights(scenario.main_data, args))
            flops_main = args.ft_steps * sum(batch_size[s] for s in scenario.main_data) * unit["finetune_train"]
            flops_val = len(trained["val_curve"]) * n_val * (unit["encoder"] + unit["head"])
            cost["main_training"] += flops_main
            cost["validation"] += flops_val
            result.update({"main_best_step": trained["best_step"], "val_curve_main": trained["val_curve"]})
            if args.reuse_finetuned:
                record = {"scenario": scenario.name, "seconds": seconds["main_training"],
                          "peak_gpu_mb": common.peak_memory_mb(device), "flops_main_training": flops_main,
                          "flops_validation": flops_val, "best_step": trained["best_step"],
                          "val_curve": trained["val_curve"]}
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                partial = checkpoint.with_suffix(".tmp")
                torch.save({"state": clf.state_dict(), "record": record}, partial)
                partial.replace(checkpoint)  # appears whole or not at all
    result["main_reused_from"] = reused["scenario"] if reused else None
    clf.requires_grad_(False)
    clf.eval()
    # The helper's initialisation and batch order then don't depend on whether the main
    # model was trained or loaded, so 8 and 8C see the same main model and the same helper RNG.
    common.seed_everything(args.seed)

    # The encoder is frozen from here on, so each source's features are computed once.
    cache = {}

    def features(source):
        if source not in cache:
            images = val_set if source == "val" else data[source]
            with timed("feature_extraction"):
                cache[source] = common.extract_features(clf, images, args)
            cost["feature_extraction"] += len(images) * unit["encoder"]
        return cache[source]

    if scenario.main == "linear":
        sources, val_features = [(features(s), batch_size[s]) for s in scenario.main_data], features("val")
        clf.head.requires_grad_(True)
        with timed("main_training"):
            trained = common.train_on_features(clf.head, sources, val_features, args.linear_steps, args.linear_lr,
                                               args, "final layer", loss_weights(scenario.main_data, args))
        clf.head.requires_grad_(False)
        result.update({"main_best_step": trained["best_step"], "val_curve_main": trained["val_curve"]})
        cost["main_training"] += args.linear_steps * sum(bs for _, bs in sources) * unit["head_train"]
        cost["validation"] += len(trained["val_curve"]) * n_val * unit["head"]
    result["main_val_accuracy"] = common.feature_accuracy(clf.head, features("val"))
    cost["validation"] += n_val * unit["head"]

    # 2. Helper on the frozen main model's features.
    helper, weight = None, 0.0
    if scenario.helper_data:
        helper = common.make_helper(clf.head.in_features, len(classes)).to(device)
        sources, val_features = [(features(s), batch_size[s]) for s in scenario.helper_data], features("val")
        with timed("helper_training"):
            trained = common.train_on_features(helper, sources, val_features, args.helper_steps, args.helper_lr,
                                               args, "helper", loss_weights(scenario.helper_data, args))
            helper.requires_grad_(False)
            weight, result["combined_val_accuracy"] = common.choose_weight(clf.head, helper, val_features)
        result.update({"helper_val_accuracy": trained["best_val_accuracy"], "helper_best_step": trained["best_step"],
                       "val_curve_helper": trained["val_curve"]})
    result["helper_weight"] = weight

    common.sync(device)
    result["train_seconds"] = time.perf_counter() - start
    result["train_peak_gpu_mb"] = common.peak_memory_mb(device)
    if reused:  # count the original fine-tuning, not the time spent loading it
        result["train_seconds"] += reused["seconds"] - load_seconds
        result["train_peak_gpu_mb"] = max(result["train_peak_gpu_mb"] or 0, reused["peak_gpu_mb"] or 0) or None
    result.update({f"{phase}_seconds": value for phase, value in seconds.items()})

    if helper is not None:  # measured after the clock stops
        unit.update(flops.helper_per_image(helper, clf.head.in_features, device))
        cost["helper_training"] += args.helper_steps * sum(bs for _, bs in sources) * unit["helper_train"]
        cost["validation"] += (len(trained["val_curve"]) * n_val * unit["helper"]
                               + n_val * (unit["head"] + unit["helper"]))  # choosing the weight

    # 3. Real test images.
    result.update(common.evaluate(clf, helper, weight, test_set, args))
    inference = unit["encoder"] + unit["head"] + (unit["helper"] if helper is not None else 0)
    result.update({f"flops_{name}": value for name, value in cost.items()})
    result.update({"flops_train_total": sum(cost.values()), "flops_inference_per_image": inference,
                   "flops_test_total": inference * len(test_set)})
    result.update({f"flops_per_image_{name}": value for name, value in unit.items()})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{scenario.name}_seed{args.seed}.json").write_text(json.dumps(result, indent=2))
    print({k: v for k, v in result.items()
           if not k.startswith("val_curve") and k not in ("settings", "test_predictions", "test_per_class_accuracy")})
    return result


def main(scenario, argv=None):
    run(scenario, parse_args(argv))
