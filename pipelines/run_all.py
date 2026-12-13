"""Run the scenarios over several seeds and summarise them, or run a pilot to choose step counts.

    python -m pipelines.run_all [--scenarios linear_real linear_real__helper_synth ...]
                                [--seeds 0 1 2 3 4] [--finetune-seeds 0 1 2] [runner options...]

--scenarios takes scenario names (the script names in pipelines/scenarios/, e.g.
linear_real__helper_aug) or their labels (1-8 for the proposal's scenarios, 0, 3C,
2A, ... for controls; see pipelines/README.md). With no --scenarios, everything
runs except controls whose extra data doesn't exist yet (*_extrareal need
--extended-splits, *_aug need --augmented-dir); those are skipped with a message.

Scenarios 4, 8 and 8C fine-tune the same main model (real images only), so with
the same seed it is trained once, by whichever runs first, and loaded by the
others (see runner.py, --checkpoint-dir).

Writes results/<scenario>_seed<N>.json for every run, results/summary.csv (one row
per run), results/summary_mean_std.csv (mean, std and count per scenario) and
results/per_species.csv (test accuracy per species, mean over seeds).
A run whose <scenario>_seed<N>.json is already in --out-dir is read back instead of
redone, so a crashed run_all can simply be restarted; --rerun redoes them.
Full fine-tuning scenarios (finetune_*) use --finetune-seeds because they are the
expensive ones; the rest use --seeds.

    python -m pipelines.run_all --pilot [--scenarios 1 2 4 5 6 7] [--linear-steps 2000 --ft-steps 1000 ...]

Pilot: runs each scenario once (first seed) with the step budgets given, writes
results/pilot/pilot_curves.csv (validation accuracy at every check) and suggests
a step count per model type: the step where the slowest scenario of that type
gets within --tolerance of its best validation accuracy, plus 20% margin.
"""
import argparse
import importlib
import json
import math
import pkgutil

import pandas as pd

import pipelines.scenarios
from pipelines import costs
from pipelines.runner import augmented_source, data_sources, parse_args, run

METRICS = ["test_accuracy", "test_macro_f1", "test_ece", "test_nll", "train_seconds", "train_peak_gpu_mb", "inference_ms_per_image",
           "inference_peak_gpu_mb", "main_val_accuracy", "helper_val_accuracy", "combined_val_accuracy",
           "helper_weight", "main_best_step", "helper_best_step", "flops_train_total", "flops_inference_per_image",
           "main_training_seconds", "feature_extraction_seconds", "helper_training_seconds"]
STEP_FLAGS = {"linear": "--linear-steps", "finetune": "--ft-steps", "helper": "--helper-steps"}


def sort_key(scenario):
    """Proposal order by label: each scenario followed by its controls (3, 3C); then S."""
    digits = "".join(ch for ch in scenario.label if ch.isdigit())
    return (int(digits) if digits else 100, scenario.label)


def all_scenarios():
    """Every scenario in pipelines/scenarios/, by name, in proposal order."""
    found = [importlib.import_module(f"pipelines.scenarios.{m.name}").SCENARIO
             for m in pkgutil.iter_modules(pipelines.scenarios.__path__)]
    return {s.name: s for s in sorted(found, key=sort_key)}


def resolve(choice, scenarios):
    """A scenario name, or a label such as 3 or 3c (any case)."""
    if choice in scenarios:
        return choice
    by_label = {s.label.lower(): name for name, s in scenarios.items()}
    return by_label.get(choice.lower())


def missing_data(scenario, args):
    """Why a scenario can't run yet (its synthetic folder or extended splits are missing), or None."""
    synthetic, extended = data_sources(scenario, args)
    for folder in (synthetic, augmented_source(scenario, args)):
        if folder and not (folder.is_dir() and any(p.is_dir() for p in folder.iterdir())):
            return f"no images in {folder}"
    if extended and not (extended / "train.csv").exists():
        return f"no {extended / 'train.csv'} (make it with extend_real.py)"
    return None


PER_RUN_LISTS = ("settings", "test_predictions", "test_per_class_accuracy")


def write_per_species(results, out_dir):
    """per_species.csv: test accuracy per species for every scenario, mean over seeds."""
    rows = [{"name": r["name"], "label": r["label"], "seed": r["seed"], "class": c, "accuracy": acc}
            for r in results for c, acc in enumerate(r.get("test_per_class_accuracy") or [])]
    if not rows:
        return
    table = pd.DataFrame(rows).groupby(["label", "name", "class"], sort=False)["accuracy"].agg(["mean", "std", "count"])
    table.reset_index().to_csv(out_dir / "per_species.csv", index=False)
    print(f"Wrote {out_dir / 'per_species.csv'}")


def write_summary(results, out_dir):
    rows = pd.DataFrame([{k: (", ".join(v) if isinstance(v, (tuple, list)) else v) for k, v in r.items()
                          if not k.startswith("val_curve") and k not in PER_RUN_LISTS} for r in results])
    rows.to_csv(out_dir / "summary.csv", index=False)

    metrics = [m for m in METRICS if m in rows and rows[m].notna().any()]
    stats = rows.groupby("name", sort=False)[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats.insert(0, "n_seeds", rows.groupby("name", sort=False).size())
    stats.insert(0, "label", rows.groupby("name", sort=False)["label"].first())
    stats.reset_index().to_csv(out_dir / "summary_mean_std.csv", index=False)

    print(f"\nWrote {out_dir / 'summary.csv'} and {out_dir / 'summary_mean_std.csv'}")
    for name, row in stats.iterrows():
        std = 0.0 if pd.isna(row["test_accuracy_std"]) else row["test_accuracy_std"]
        print(f"  {row['label']:>3s} {name:30s} test accuracy {row['test_accuracy_mean']:.4f} ± {std:.4f}  (n={int(row['n_seeds'])})")
    costs.write_costs(rows, out_dir)
    write_per_species(results, out_dir)


def plateau_step(curve, tolerance):
    """First checked step whose validation accuracy is within `tolerance` of the curve's best."""
    best = max(acc for _, acc in curve)
    return next(step for step, acc in curve if acc >= best - tolerance)


def write_pilot(results, out_dir, eval_every, tolerance):
    rows, groups = [], {}
    for r in results:
        for stage, key in ((r["main"], "val_curve_main"), ("helper", "val_curve_helper")):
            if key not in r:
                continue
            curve = r[key]
            rows += [{"scenario": r["name"], "model": stage, "step": step, "val_accuracy": acc} for step, acc in curve]
            groups.setdefault(stage, []).append((r["name"], plateau_step(curve, tolerance), curve[-1][0]))
    pd.DataFrame(rows).to_csv(out_dir / "pilot_curves.csv", index=False)

    suggestion = {}
    print(f"\nWrote {out_dir / 'pilot_curves.csv'}\nSuggested step counts (within {tolerance} of best, +20% margin):")
    for stage, runs in groups.items():
        name, plateau, budget = max(runs, key=lambda run: run[1])
        steps = min(budget, max(eval_every, math.ceil(plateau * 1.2 / eval_every) * eval_every))
        still_improving = plateau > 0.8 * budget
        suggestion[stage] = {"flag": STEP_FLAGS[stage], "suggested_steps": steps, "slowest_scenario": name,
                             "plateau_step": plateau, "pilot_budget": budget, "still_improving": still_improving}
        note = "  <- still improving near the end: rerun the pilot with a longer budget" if still_improving else ""
        print(f"  {STEP_FLAGS[stage]} {steps}   (slowest: {name}, levels off at step {plateau} of {budget}){note}")
    (out_dir / "pilot_suggestion.json").write_text(json.dumps(suggestion, indent=2) + "\n")


def main():
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--scenarios", nargs="+", help="Scenario names or labels, e.g. linear_real 3 3C")
    pick.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    pick.add_argument("--finetune-seeds", type=int, nargs="+", default=[0, 1, 2])
    pick.add_argument("--pilot", action="store_true")
    pick.add_argument("--rerun", action="store_true",
                      help="Redo runs whose <scenario>_seed<N>.json is already in --out-dir (default: read them back)")
    pick.add_argument("--tolerance", type=float, default=0.005, help="Pilot: accuracy gap that counts as levelled off")
    chosen, rest = pick.parse_known_args()
    args = parse_args(rest)
    if chosen.pilot:
        args.out_dir = args.out_dir / "pilot"

    scenarios = all_scenarios()
    names = [resolve(choice, scenarios) for choice in chosen.scenarios or []]
    unknown = [choice for choice, name in zip(chosen.scenarios or [], names) if name is None]
    if unknown:
        raise SystemExit(f"Unknown scenarios {unknown}; choose from: "
                         + ", ".join(f"{s.name} ({s.label})" for s in scenarios.values()))
    todo = []
    for sid in names or scenarios:
        reason = missing_data(scenarios[sid], args)
        if reason and chosen.scenarios:
            raise SystemExit(f"Can't run scenario {sid}: {reason}")
        if reason:
            print(f"Skipping scenario {sid}: {reason}")
        else:
            todo.append(scenarios[sid])

    results = []
    for scenario in todo:
        seeds = chosen.finetune_seeds if scenario.main == "finetune" else chosen.seeds
        for seed in seeds[:1] if chosen.pilot else seeds:
            # A run whose result is already in --out-dir (e.g. before a crash) is read back, not redone.
            done = args.out_dir / f"{scenario.name}_seed{seed}.json"
            if done.exists() and not chosen.rerun:
                print(f"== {scenario.name} (seed {seed}): already done, reading {done}")
                results.append(json.loads(done.read_text()))
            else:
                results.append(run(scenario, argparse.Namespace(**{**vars(args), "seed": seed})))

    if chosen.pilot:
        write_pilot(results, args.out_dir, args.eval_every, chosen.tolerance)
    else:
        write_summary(results, args.out_dir)


if __name__ == "__main__":
    main()
