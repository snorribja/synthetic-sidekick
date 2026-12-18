"""Why does mixing beat the helper under full fine-tuning (5A 58.0 vs 8C 54.5), when they tie on frozen CLIP
(2A 52.8 vs 3C 52.2)? Is the gain in the encoder's features, or in how the data is combined?

For each seed, three image encoders:
  clip         original CLIP, frozen (reference: the final-layer scenarios' encoder)
  ft_real      scenario 4's fine-tuned model (real images only), loaded from outputs/checkpoints
  ft_real_aug  scenario 5A's fine-tuned model (real + augmented, mixed). 5A's saved models were deleted
               after the final run, so it is retrained with the run file's settings and saved in
               --checkpoint-dir (GPU training is not bit-for-bit repeatable: its accuracy is checked
               against the run file, not expected to match exactly)

and on each encoder's frozen features:
  own                     the encoder's own head (zero-shot head for clip; the fine-tuned head otherwise)
  probe_real              a new head, initialised from the zero-shot head, trained on the 16 real images
                          per species with the final layer's settings (scenario 1 on this encoder)
  probe_real_aug          the same on real + augmented, mixed (scenario 2A on this encoder)
  helper_aug              the augmented-image helper alone (runner.py's procedure and settings)
  own+helper_aug          own head + that helper, w chosen on validation (on ft_real this is 8C exactly)
  probe_real+helper_aug   probe_real + that helper (scenario 3C on this encoder)
  *_oracle                the same two combinations with w chosen on the test set: the most any single
                          weight could give, so whether a better weighting rule could close the gap

Experiment 1: does 5A's encoder carry the gain? ft_real_aug/probe_real against ft_real/own (scenario 4) and
  ft_real_aug/own (5A). If a head trained on real images alone gets close to 5A, the gain is in the features.
Experiment 2: does a helper on 5A's encoder close the gap? ft_real_aug/probe_real+helper_aug against
  ft_real_aug/own (5A) and ft_real/own+helper_aug (8C). If it reaches 5A, the helper was losing only
  because it sat on scenario 4's features.
Caveat: ft_real_aug was trained on the augmented images, so its helper sees features of images the encoder
already fitted (as 8C's helper did not); compare helper_aug alone across encoders with that in mind.

GPU: about 13 min per seed on an L4 (one 5A fine-tuning plus feature extraction for three encoders).
Each finished seed is appended to the runs CSV, and seeds already there are skipped on a rerun.

    python -m pipelines.analysis.encoder_probe --results results/final
    modal run --detach scripts/modal_app.py --job encoder_probe --gpu L4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score

from pipelines import common, tracking
from pipelines.analysis.calibration_controls import metrics, run_args, run_settings

ENCODERS = ("clip", "ft_real", "ft_real_aug")
# (encoder, method) pairs compared by seed: (name, a, b), reported as a - b
PAIRS = [
    ("exp1: 5A encoder + real-only head vs 4", ("ft_real_aug", "probe_real"), ("ft_real", "own")),
    ("exp1: 5A encoder + real-only head vs 5A", ("ft_real_aug", "probe_real"), ("ft_real_aug", "own")),
    ("exp1: real-only head, 5A encoder vs 4's", ("ft_real_aug", "probe_real"), ("ft_real", "probe_real")),
    ("exp1: real-only head, 4's encoder vs CLIP", ("ft_real", "probe_real"), ("clip", "probe_real")),
    ("exp2: helper on 5A encoder vs 5A", ("ft_real_aug", "probe_real+helper_aug"), ("ft_real_aug", "own")),
    ("exp2: helper on 5A encoder vs 8C", ("ft_real_aug", "probe_real+helper_aug"), ("ft_real", "own+helper_aug")),
    ("exp2: 8C with w chosen on test vs 5A", ("ft_real", "own+helper_aug_oracle"), ("ft_real_aug", "own")),
    ("exp2: helper on top of 5A",("ft_real_aug", "own+helper_aug"), ("ft_real_aug", "own")),
    ("head-level mixing vs helper, 5A encoder", ("ft_real_aug", "probe_real_aug"),
     ("ft_real_aug", "probe_real+helper_aug")),
    ("head-level mixing vs helper, 4's encoder", ("ft_real", "probe_real_aug"), ("ft_real", "probe_real+helper_aug")),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results/final"), help="Run files of the final runs")
    p.add_argument("--checkpoint-dir", type=Path, default=Path("outputs/checkpoints/encoder_probe"),
                   help="Where retrained 5A models are saved and looked for")
    p.add_argument("--out", type=Path, default=Path("results/encoder_probe"))
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="Default: every seed with a 5A run file")
    p.add_argument("--device", default=common.pick_device())
    return p.parse_args(argv)


# ---------------------------------------------------------------- encoders

def base_classifier(classes, args):
    model, preprocess = common.load_clip(args.device)
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), args.device)
    clf = common.Classifier(model.visual, head)
    del model
    return clf, preprocess


def encoder(name, seed, classes, refs, a, args):
    """The classifier whose encoder is `name`, frozen, and its preprocessing."""
    if name == "ft_real_aug":
        common.seed_everything(seed)  # as runner.py, before building the model
    clf, preprocess = base_classifier(classes, args)
    if name == "ft_real":
        path = Path(refs["4"]["main_checkpoint"])
        if not path.exists():
            raise SystemExit(f"{path} is missing (scenario 4's saved model for seed {seed})")
        clf.load_state_dict(torch.load(path, map_location=args.device, weights_only=False)["state"])
    elif name == "ft_real_aug":
        saved = [p for p in (Path(refs["5A"]["main_checkpoint"]), args.checkpoint_dir / f"5A_seed{seed}.pt")
                 if p.exists()]
        if saved:
            print(f"  loading 5A's model from {saved[0]}")
            clf.load_state_dict(torch.load(saved[0], map_location=args.device, weights_only=False)["state"])
        else:
            print(f"  retraining 5A, seed {seed}")
            sources = [(common.SplitDataset(args.splits / "train.csv", preprocess), a.real_batch),
                       (common.synthetic_dataset(args.augmented_dir, classes, preprocess), a.synthetic_batch)]
            val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
            clf.requires_grad_(True)
            begin = time.perf_counter()
            trained = common.finetune(clf, sources, val_set, a)
            record = {"seconds": time.perf_counter() - begin, "best_step": trained["best_step"],
                      "val_curve": trained["val_curve"], "settings": vars(a)}
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            path = args.checkpoint_dir / f"5A_seed{seed}.pt"
            torch.save({"state": clf.state_dict(), "record": record}, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
    clf.requires_grad_(False)
    return clf.eval(), preprocess


def features_and_helper(clf, preprocess, seed, classes, a, args):
    """Features of every set, and a fresh helper, in runner.py's order of random draws after the main model
    (seed, val features, helper init, helper data features), so on scenario 4's encoder it reproduces 8C."""
    sets = {"train": common.SplitDataset(args.splits / "train.csv", preprocess),
            "test": common.SplitDataset(args.splits / "test.csv", preprocess)}
    val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
    augmented = common.synthetic_dataset(args.augmented_dir, classes, preprocess)
    with torch.no_grad():
        f = {name: common.extract_features(clf, images, a) for name, images in sets.items()}
        common.seed_everything(seed)
        f["val"] = common.extract_features(clf, val_set, a)
        helper = common.make_helper(clf.head.in_features, len(classes)).to(args.device)
        f["augmented"] = common.extract_features(clf, augmented, a)
    return f, helper


# ---------------------------------------------------------------- heads, helpers and combinations

@torch.no_grad()
def probs_of(module, x):
    module.eval()
    return module(x).softmax(-1)


def probe(zeroshot, sources, f, seed, a):
    common.seed_everything(seed)
    head = torch.nn.Linear(zeroshot.in_features, zeroshot.out_features).to(a.device)
    head.load_state_dict(zeroshot.state_dict())
    common.train_on_features(head, sources, f["val"], a.linear_steps, a.linear_lr, a, "probe")
    head.requires_grad_(False)
    return head.eval()


def evaluate_encoder(clf, f, helper, zeroshot, seed, a):
    """Validation and test probabilities of every method on this encoder, and the helper weights chosen."""
    common.train_on_features(helper, [(f["augmented"], a.synthetic_batch)], f["val"], a.helper_steps, a.helper_lr,
                             a, "helper (augmented)")
    helper.requires_grad_(False)
    heads = {"own": clf.head,
             "probe_real": probe(zeroshot, [(f["train"], a.real_batch)], f, seed, a),
             "probe_real_aug": probe(zeroshot, [(f["train"], a.real_batch), (f["augmented"], a.synthetic_batch)],
                                     f, seed, a),
             "helper_aug": helper}
    probs = {name: {split: probs_of(m, f[split][0]) for split in ("val", "test")} for name, m in heads.items()}
    weights = {}
    for main in ("own", "probe_real"):
        w, _ = common.choose_weight(heads[main], helper, f["val"])
        weights[f"{main}+helper_aug"] = w
        probs[f"{main}+helper_aug"] = {split: common.combine(probs[main][split], probs["helper_aug"][split], w)
                                       for split in ("val", "test")}
        # Upper bound on any single weight: w chosen on the test set itself. If even this stays below 5A,
        # no better way of choosing w closes the gap.
        y = f["test"][1]
        accs = [(common.combine(probs[main]["test"], probs["helper_aug"]["test"], w).argmax(-1) == y).float().mean()
                for w in torch.linspace(0, 1, 21).tolist()]
        w = torch.linspace(0, 1, 21)[int(torch.stack(accs).argmax())].item()
        weights[f"{main}+helper_aug_oracle"] = w
        probs[f"{main}+helper_aug_oracle"] = {split: common.combine(probs[main][split], probs["helper_aug"][split], w)
                                              for split in ("val", "test")}
    return probs, weights


def rows_for(seed, name, probs, weights, y_test):
    rows = []
    y = y_test.cpu().numpy()
    for method, p in probs.items():
        pred = p["test"].argmax(-1).cpu().numpy()
        rows.append({"seed": seed, "encoder": name, "method": method, **metrics(p["test"], y_test),
                     "macro_f1": f1_score(y, pred, average="macro") * 100, "helper_weight": weights.get(method)})
    return rows


# ---------------------------------------------------------------- per seed and summary

def run_seed(seed, classes, refs, args):
    a = run_args(refs["5A"]["settings"], args)
    rows, check = [], {"seed": seed}
    zeroshot = None
    for name in ENCODERS:
        print(f"== seed {seed}, encoder {name}")
        clf, preprocess = encoder(name, seed, classes, refs, a, args)
        f, helper = features_and_helper(clf, preprocess, seed, classes, a, args)
        if zeroshot is None:  # clip runs first: its own head is the zero-shot head
            zeroshot = torch.nn.Linear(clf.head.in_features, clf.head.out_features).to(args.device)
            zeroshot.load_state_dict(clf.head.state_dict())
            zeroshot.requires_grad_(False)
        probs, weights = evaluate_encoder(clf, f, helper, zeroshot, seed, a)
        rows += rows_for(seed, name, probs, weights, f["test"][1])
        own = probs["own"]["test"].argmax(-1).cpu().numpy()
        if name == "ft_real":  # reproduction checks against the run files
            combo = probs["own+helper_aug"]["test"].argmax(-1).cpu().numpy()
            check.update(ft_real_same_predictions_as_4=float((own == np.array(refs["4"]["test_predictions"])).mean()),
                         helper_same_predictions_as_8C=float((combo == np.array(refs["8C"]["test_predictions"])).mean()),
                         helper_w=weights["own+helper_aug"], helper_w_8C=refs["8C"]["helper_weight"])
        if name == "ft_real_aug":
            check.update(ft_real_aug_accuracy=float((own == f["test"][1].cpu().numpy()).mean()) * 100,
                         ft_real_aug_accuracy_run_file=refs["5A"]["test_accuracy"] * 100,
                         ft_real_aug_same_predictions_as_5A=float(
                             (own == np.array(refs["5A"]["test_predictions"])).mean()))
        del clf, f, helper
        if args.device == "cuda":
            torch.cuda.empty_cache()
    return rows, check


def summarise(runs, out):
    cols = ["accuracy", "macro_f1", "ece", "nll", "helper_weight"]
    summary = runs.groupby(["encoder", "method"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary.to_csv(out / "encoder_probe.csv")
    acc = runs.set_index(["encoder", "method", "seed"])["accuracy"]
    tests = []
    for label, x, y in PAIRS:
        if x not in acc.index.droplevel(2) or y not in acc.index.droplevel(2):
            continue
        ax, ay = acc.loc[x], acc.loc[y]
        seeds = ax.index.intersection(ay.index)
        d = ax[seeds] - ay[seeds]
        tests.append({"comparison": label, "a": "/".join(x), "b": "/".join(y), "a_minus_b": d.mean(), "std": d.std(),
                      "p_paired_t": ttest_rel(ax[seeds], ay[seeds]).pvalue if len(seeds) > 1 else None,
                      "seeds_a_better": int((d > 0).sum()), "n_seeds": len(seeds)})
    tests = pd.DataFrame(tests)
    # Share of 5A's gain over scenario 4 that a real-only head on 5A's encoder keeps, per seed.
    share = None
    try:
        gain = acc.loc[("ft_real_aug", "own")] - acc.loc[("ft_real", "own")]
        kept = acc.loc[("ft_real_aug", "probe_real")] - acc.loc[("ft_real", "own")]
        share = (kept / gain).replace([np.inf, -np.inf], np.nan)
    except KeyError:
        pass
    tests.to_csv(out / "encoder_probe_tests.csv", index=False)
    return summary, tests, share


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    classes = common.load_classes(args.splits)
    names = {"4": "finetune_real", "5A": "finetune_real_aug", "8C": "finetune_real__helper_aug"}
    seeds = args.seeds if args.seeds is not None else sorted(
        int(p.stem.rsplit("seed", 1)[1]) for p in args.results.glob(f"{names['5A']}_seed*.json"))
    runs_path, check_path = args.out / "encoder_probe_runs.csv", args.out / "encoder_probe_check.csv"
    runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
    checks = pd.read_csv(check_path) if check_path.exists() else pd.DataFrame()
    done = set(runs["seed"]) if len(runs) else set()
    for seed in seeds:
        if seed in done:
            print(f"seed {seed} already in {runs_path}, skipped")
            continue
        refs = {k: run_settings(args.results, seed, n) for k, n in names.items()}
        missing = [names[k] for k, v in refs.items() if v is None]
        if missing:
            print(f"seed {seed}: no run file for {missing}, skipped")
            continue
        rows, check = run_seed(seed, classes, refs, args)
        runs = pd.concat([runs, pd.DataFrame(rows)], ignore_index=True)
        checks = pd.concat([checks, pd.DataFrame([check])], ignore_index=True)
        runs.to_csv(runs_path, index=False)  # after every seed, so a crash keeps the finished ones
        checks.to_csv(check_path, index=False)
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in check.items()})

    if not len(runs):
        raise SystemExit("No seeds finished")
    args.seed = seeds
    info = tracking.provenance(args)
    (args.out / "encoder_probe_info.json").write_text(json.dumps(info, indent=2, default=str) + "\n")
    summary, tests, share = summarise(runs, args.out)
    pd.set_option("display.width", 200)
    print("\nTest accuracy etc. by encoder and method, mean over seeds (%):")
    print(summary[[c for c in summary.columns if c.endswith("_mean")] + ["accuracy_std"]].round(2).to_string())
    print("\nPaired by seed (accuracy points):")
    print(tests.round(3).to_string(index=False))
    if share is not None:
        print(f"\nShare of 5A's gain over 4 kept by a real-only head on 5A's encoder: "
              f"{share.mean():.2f} ± {share.std():.2f} (per-seed mean ± std)")
    print(f"\nWrote {args.out}/encoder_probe*.csv")


if __name__ == "__main__":
    main()
