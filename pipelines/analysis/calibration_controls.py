"""Is the synthetic helper's calibration gain just softening? The helper's output is averaged with
the main model's, (1 - w) p_main + w p_helper, and a less confident helper makes the average less
confident. This compares the helper with controls that soften the main model with no helper:

  main                 the main model alone (scenario 4, or 1)
  main_ts              main model, temperature-scaled (T fitted on validation NLL)
  uniform_same_w       (1 - w) p_main + w / K, with the synthetic helper's own w, per seed
  uniform_best         the same with w fitted on validation NLL (the best a uniform blend can do)
  helper_synth         main + synthetic helper (scenario 8, or 3)
  helper_synth_ts      that combination, temperature-scaled
  helper_aug           main + augmented-image helper (8C, or 3C): a helper that softens differently
  helper_aug_ts        that combination, temperature-scaled
  main_ts+helper_synth temperature-scaled main + synthetic helper, w re-chosen on validation
                       accuracy (does the helper still help calibration once the main model is?)
  trust_scaled         test 4: the helper's weight per species, w x trust / mean trust, where trust is
  trust_free           the synthetic helper's accuracy on the real training photos (never seen by it),
                       shrunk towards its mean; trust_free = 0.5 x trust, no validation photos at all.
                       The weight is that of the species the main model predicts. As gap_experiments.py
                       experiment 2, but here also for the fine-tuned main model, where the helper helps.
  main_ts_synthetic    main model temperature-scaled with T fitted on the DataDream images instead of
                       the real validation photos
  main_ts_synthetic_centred  the same after moving them by the shared real-synthetic shift
  main_ts_train        T fitted on the training photos (seen in training: expected overconfident)
                       None of these three needs real validation photos.

Uniform blending and temperature scaling never change the predicted class, so they keep the main
model's accuracy: if they match the helper's ECE, the helper's calibration gain is softening.

Two settings:
  finetune  the saved fully fine-tuned models of scenario 4 (outputs/checkpoints, the path is in
            each finetune_real__helper_synth run file); helpers retrained exactly as runner.py
            does (same seed, same order of random draws), so they reproduce 8 and 8C, checked
            against the run files. GPU: feature extraction, about 2 min per seed.
  linear    frozen CLIP, final layer and helpers retrained per seed with the run files' settings
            (scenarios 1, 3, 3C). Uses synthetic_quality.py's feature cache; CPU is enough.

    python -m pipelines.analysis.calibration_controls --results results/final
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr, ttest_rel

from pipelines import common, tracking
from pipelines.analysis.synthetic_quality import frozen_features


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results/final"), help="Run files of the final runs")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/quality"))
    p.add_argument("--features", type=Path, default=None, help="A synthetic_quality.py cache file to use as is")
    p.add_argument("--out", type=Path, default=None, help="Default: <results>/calibration_controls*")
    p.add_argument("--settings", nargs="+", default=["linear", "finetune"], choices=["linear", "finetune"])
    p.add_argument("--seeds", type=int, nargs="*", default=None, help="Default: every seed with a run file")
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    return p.parse_args(argv)


# ---------------------------------------------------------------- calibration tools

def metrics(probs, y):
    probs = probs.double().cpu()
    y = y.cpu()
    conf, pred = probs.max(-1)
    correct = (pred == y).double()
    onehot = torch.nn.functional.one_hot(y, probs.shape[1]).double()
    return {"accuracy": correct.mean().item() * 100,
            "ece": common.calibration_error(conf.numpy(), correct.numpy()) * 100,
            "nll": -probs.gather(1, y[:, None]).clamp_min(1e-12).log().mean().item(),
            "brier": ((probs - onehot) ** 2).sum(-1).mean().item(),
            "confidence": conf.mean().item() * 100}


def nll(probs, y):
    return -probs.gather(1, y[:, None]).clamp_min(1e-12).log().mean().item()


def scale(probs, t):
    return (probs.clamp_min(1e-12).log() / t).softmax(-1)


def fit_temperature(probs, y):
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    return float(min(grid, key=lambda t: nll(scale(probs, t), y)))


def fit_uniform(probs, y):
    k = probs.shape[1]
    return float(min(np.linspace(0, 1, 101), key=lambda w: nll((1 - w) * probs + w / k, y)))


def best_weight_by_accuracy(p_main, p_help, y, steps=21):
    best_w, best = 0.0, -1.0
    for w in torch.linspace(0, 1, steps).tolist():
        acc = (common.combine(p_main, p_help, w).argmax(-1) == y).float().mean().item()
        if acc > best:
            best_w, best = w, acc
    return best_w


def trust_score(helper_probs, y, n, shrink=16.0):
    """Per species: the synthetic helper's accuracy on the real training photos (which it never
    saw), shrunk towards its mean by `shrink` pseudo-photos, as gap_experiments.py."""
    pred = helper_probs.argmax(-1)
    hits = torch.stack([(pred[y == c] == c).float().sum() for c in range(n)])
    counts = torch.stack([(y == c).float().sum() for c in range(n)])
    raw = hits / counts
    return (hits + shrink * raw.mean()) / (counts + shrink)


def controls(val, test, y_val, y_test, trust=None, trust_scale=0.5, fit=None):
    """val/test: dicts of probabilities 'main', 'synth', 'aug' (helper alone) and weights w_synth, w_aug.
    fit: optional {name: (main model's probabilities, labels)} on sets other than the real validation
    photos, each giving main_ts_<name>: temperature scaling with no real validation photos."""
    rows = {}
    k = val["main"].shape[1]
    w_s, w_a = val["w_synth"], val["w_aug"]

    def add(name, pv, pt):
        rows[name] = metrics(pt, y_test)
        return pv, pt

    add("main", val["main"], test["main"])
    t = fit_temperature(val["main"], y_val)
    mv_ts, mt_ts = add("main_ts", scale(val["main"], t), scale(test["main"], t))
    rows["main_ts"]["temperature"] = t
    add("uniform_same_w", (1 - w_s) * val["main"] + w_s / k, (1 - w_s) * test["main"] + w_s / k)
    rows["uniform_same_w"]["w"] = w_s
    wu = fit_uniform(val["main"], y_val)
    add("uniform_best", None, (1 - wu) * test["main"] + wu / k)
    rows["uniform_best"]["w"] = wu
    for name, w in (("synth", w_s), ("aug", w_a)):
        cv, ct = common.combine(val["main"], val[name], w), common.combine(test["main"], test[name], w)
        add(f"helper_{name}", cv, ct)
        rows[f"helper_{name}"]["w"] = w
        t = fit_temperature(cv, y_val)
        add(f"helper_{name}_ts", None, scale(ct, t))
        rows[f"helper_{name}_ts"]["temperature"] = t
        rows[f"{name}_helper_alone"] = metrics(test[name], y_test)
    for name, (p_fit, y_fit) in (fit or {}).items():
        t_fit = fit_temperature(p_fit, y_fit)
        add(f"main_ts_{name}", None, scale(test["main"], t_fit))
        rows[f"main_ts_{name}"]["temperature"] = t_fit
    w = best_weight_by_accuracy(mv_ts, val["synth"], y_val)
    add("main_ts+helper_synth", None, common.combine(mt_ts, test["synth"], w))
    rows["main_ts+helper_synth"]["w"] = w
    if trust is not None:  # test 4: per-species helper weight, by the species the main model predicts
        pick = test["main"].argmax(-1)
        scaled = (w_s * trust / trust.mean()).clamp(0, 1)[pick][:, None]
        free = (trust_scale * trust).clamp(0, 1)[pick][:, None]
        add("trust_scaled", None, common.combine(test["main"], test["synth"], scaled))
        add("trust_free", None, common.combine(test["main"], test["synth"], free))
    return rows


def per_species(probs, y_test, trust, n):
    """Per-species test accuracy of main, helper_synth and trust_free, with the trust score."""
    def acc(p):
        pred = p.argmax(-1)
        return [(pred[y_test == c] == c).float().mean().item() * 100 for c in range(n)]
    t = probs["test"]
    w = probs["val"]["w_synth"]
    free = (0.5 * trust).clamp(0, 1)[t["main"].argmax(-1)][:, None]
    return pd.DataFrame({"label": range(n), "trust": trust.cpu().numpy(), "main": acc(t["main"]),
                         "helper_synth": acc(common.combine(t["main"], t["synth"], w)),
                         "trust_free": acc(common.combine(t["main"], t["synth"], free)),
                         "helper_alone": acc(t["synth"])})


# ---------------------------------------------------------------- settings

def run_settings(results, seed, name):
    path = results / f"{name}_seed{seed}.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_args(settings, args):
    s = SimpleNamespace(**settings)
    s.device = args.device  # loader settings stay the runs' own (each loader draws from the RNG)
    return s


def train_helper(source, val, a, n, seed=None):
    if seed is not None:
        common.seed_everything(seed)
    helper = common.make_helper(source[0].shape[1], n).to(a.device)
    common.train_on_features(helper, [(source, a.synthetic_batch)], val, a.helper_steps, a.helper_lr, a, "helper")
    helper.requires_grad_(False)
    return helper.eval()


@torch.no_grad()
def probs_of(module, x):
    return module(x).softmax(-1)


@torch.no_grad()
def fit_sets(head, train, synthetic):
    """The main model's probabilities on sets that need no real validation photos: the DataDream images,
    the same moved by the shared real-synthetic shift (mean of the real training features minus mean
    of the synthetic ones, then renormalised), and the training photos it was fitted on."""
    (tx, ty), (sx, sy) = train, synthetic
    centred = torch.nn.functional.normalize(sx + (tx.mean(0) - sx.mean(0)), dim=-1)
    return {"synthetic": (probs_of(head, sx), sy), "synthetic_centred": (probs_of(head, centred), sy),
            "train": (probs_of(head, tx), ty)}


def linear_seed(seed, f, zeroshot, ref, args):
    a = run_args(ref["settings"], args)
    dev = args.device
    on = {k: (x.to(dev), y.to(dev)) for k, (x, y) in f.items()}
    n = zeroshot.out_features
    common.seed_everything(seed)
    head = torch.nn.Linear(zeroshot.in_features, n).to(dev)
    head.load_state_dict(zeroshot.state_dict())
    common.train_on_features(head, [(on["train"], a.real_batch)], on["val"], a.linear_steps, a.linear_lr, a,
                             "final layer")
    head.requires_grad_(False)
    head.eval()
    out = {}
    helpers = {}
    for name in ("synthetic", "augmented"):
        helpers[name] = train_helper(on[name], on["val"], a, n, seed)
    for split in ("val", "test"):
        x = on[split][0]
        out[split] = {"main": probs_of(head, x), "synth": probs_of(helpers["synthetic"], x),
                      "aug": probs_of(helpers["augmented"], x)}
    out["trust"] = trust_score(probs_of(helpers["synthetic"], on["train"][0]), on["train"][1], n)
    out["fit"] = fit_sets(head, on["train"], on["synthetic"])
    for name, key in (("synthetic", "w_synth"), ("augmented", "w_aug")):
        w, _ = common.choose_weight(head, helpers[name], on["val"])
        out["val"][key] = w
    return out, on["val"][1], on["test"][1], {}


def finetune_seed(seed, classes, ref8, ref8c, args):
    """Reload scenario 4's model and retrain 8's and 8C's helpers in runner.py's order of random draws."""
    a = run_args(ref8["settings"], args)
    checkpoint = Path(ref8["main_checkpoint"])
    if not checkpoint.exists():
        raise SystemExit(f"{checkpoint} is missing (scenario 4's saved model for seed {seed})")
    model, preprocess = common.load_clip(args.device)
    head = common.zeroshot_head(model, classes, common.load_prompt(args.splits), args.device)
    clf = common.Classifier(model.visual, head)
    del model
    clf.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=False)["state"])
    clf.requires_grad_(False)
    clf.eval()
    val_set = common.SplitDataset(args.splits / "val.csv", preprocess)
    test_set = common.SplitDataset(args.splits / "test.csv", preprocess)
    sources = {"synthetic": common.synthetic_dataset(args.synthetic_dir, classes, preprocess),
               "augmented": common.synthetic_dataset(args.augmented_dir, classes, preprocess)}
    train_set = common.SplitDataset(args.splits / "train.csv", preprocess)
    with torch.no_grad():  # before the seed is reset, so the helpers' random draws match runner.py
        test = common.extract_features(clf, test_set, a)
        train = common.extract_features(clf, train_set, a)
    helpers, val, source_feats = {}, None, {}
    for name in ("synthetic", "augmented"):
        # runner.py: seed, val features (the loader draws a seed), helper init, helper data features, train.
        common.seed_everything(seed)
        with torch.no_grad():
            val = common.extract_features(clf, val_set, a)
        helper = common.make_helper(clf.head.in_features, len(classes)).to(args.device)
        with torch.no_grad():
            source = common.extract_features(clf, sources[name], a)
        source_feats[name] = source
        common.train_on_features(helper, [(source, a.synthetic_batch)], val, a.helper_steps, a.helper_lr, a, "helper")
        helper.requires_grad_(False)
        helpers[name] = helper.eval()
    out = {}
    for split, (x, _) in (("val", val), ("test", test)):
        out[split] = {"main": probs_of(clf.head, x), "synth": probs_of(helpers["synthetic"], x),
                      "aug": probs_of(helpers["augmented"], x)}
    out["trust"] = trust_score(probs_of(helpers["synthetic"], train[0]), train[1], len(classes))
    out["fit"] = fit_sets(clf.head, train, source_feats["synthetic"])
    out["val"]["w_synth"], _ = common.choose_weight(clf.head, helpers["synthetic"], val)
    out["val"]["w_aug"], _ = common.choose_weight(clf.head, helpers["augmented"], val)
    # Reproduction check against the run files.
    check = {}
    for key, ref, w in (("synth", ref8, out["val"]["w_synth"]), ("aug", ref8c, out["val"]["w_aug"])):
        if ref is None:
            continue
        pred = common.combine(out["test"]["main"], out["test"][key], w).argmax(-1).cpu().numpy()
        check[f"{key}_same_predictions"] = float((pred == np.array(ref["test_predictions"])).mean())
        check[f"{key}_accuracy_run_file"] = ref["test_accuracy"] * 100
        check[f"{key}_ece_run_file"] = ref["test_ece"] * 100
        check[f"{key}_w_run_file"] = ref["helper_weight"]
    return out, val[1], test[1], check


def main(argv=None):
    args = parse_args(argv)
    out = args.out or args.results
    out.mkdir(parents=True, exist_ok=True)
    classes = common.load_classes(args.splits)
    rows, checks, species = [], [], []
    for setting in args.settings:
        names = {"linear": ("linear_real__helper_synth", "linear_real__helper_aug"),
                 "finetune": ("finetune_real__helper_synth", "finetune_real__helper_aug")}[setting]
        seeds = args.seeds if args.seeds is not None else sorted(
            int(p.stem.rsplit("seed", 1)[1]) for p in args.results.glob(f"{names[0]}_seed*.json"))
        if setting == "linear":
            f = (torch.load(args.features, weights_only=False) if args.features else frozen_features(args))["features"]
            model, _ = common.load_clip("cpu")
            zeroshot = common.zeroshot_head(model, classes, common.load_prompt(args.splits), "cpu")
            del model
        for seed in seeds:
            ref, ref_c = run_settings(args.results, seed, names[0]), run_settings(args.results, seed, names[1])
            print(f"== {setting}, seed {seed}")
            if setting == "linear":
                probs, y_val, y_test, check = linear_seed(seed, f, zeroshot, ref, args)
            else:
                probs, y_val, y_test, check = finetune_seed(seed, classes, ref, ref_c, args)
            for method, m in controls(probs["val"], probs["test"], y_val, y_test, probs["trust"],
                                        fit=probs.get("fit")).items():
                rows.append({"setting": setting, "seed": seed, "method": method, **m})
            species.append(per_species(probs, y_test, probs["trust"], len(classes)).assign(setting=setting, seed=seed))
            checks.append({"setting": setting, "seed": seed, "w_synth": probs["val"]["w_synth"],
                           "w_aug": probs["val"]["w_aug"], **check})
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in checks[-1].items()})

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "calibration_controls_runs.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "calibration_controls_check.csv", index=False)
    species = pd.concat(species)
    species.to_csv(out / "trust_per_species.csv", index=False)
    trust_rho = []
    for (setting, seed), g in species.groupby(["setting", "seed"]):
        trust_rho.append({"setting": setting, "seed": seed,
                          "trust_vs_helper_gain": spearmanr(g["trust"], g["helper_synth"] - g["main"])[0],
                          "trust_vs_helper_alone": spearmanr(g["trust"], g["helper_alone"])[0]})
    trust_rho = pd.DataFrame(trust_rho)
    cols = ["accuracy", "ece", "nll", "brier", "confidence"]
    summary = runs.groupby(["setting", "method"], sort=False)[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(out / "calibration_controls.csv")

    # Paired by seed: each control against the synthetic helper.
    tests = []
    for (setting, method), g in runs.groupby(["setting", "method"], sort=False):
        if method == "helper_synth":
            continue
        h = runs[(runs.setting == setting) & (runs.method == "helper_synth")].set_index("seed")
        g = g.set_index("seed")
        seeds = g.index.intersection(h.index)
        if len(seeds) < 2:
            continue
        for metric in ("ece", "nll"):
            d = g.loc[seeds, metric] - h.loc[seeds, metric]
            tests.append({"setting": setting, "control": method, "metric": metric,
                          "control_minus_helper": d.mean(), "std": d.std(),
                          "p_paired_t": ttest_rel(g.loc[seeds, metric], h.loc[seeds, metric]).pvalue,
                          "seeds_control_better": int((d < 0).sum()), "n_seeds": len(seeds)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "calibration_controls_tests.csv", index=False)
    args.seed = args.seeds
    (out / "calibration_controls_info.json").write_text(
        json.dumps(tracking.provenance(args, args.synthetic_dir), indent=2, default=str) + "\n")

    pd.set_option("display.width", 200)
    show = summary[[f"{c}_mean" for c in cols] + ["ece_std"]]
    print("\nTest set, mean over seeds (accuracy, ECE and confidence in %):")
    print(show.round(3).to_string())
    print("\nControl minus synthetic helper, paired by seed (negative = control better calibrated):")
    print(tests.round(3).to_string(index=False))
    print("\nTest 4, trust score vs per-species gain from the synthetic helper (Spearman, mean over seeds):")
    print(trust_rho.groupby("setting")[["trust_vs_helper_gain", "trust_vs_helper_alone"]].agg(["mean", "std"]).round(2))
    print(f"\nWrote {out}/calibration_controls*.csv and trust_per_species.csv")


if __name__ == "__main__":
    main()
