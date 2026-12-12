"""Run the scenarios over several seeds and summarise them, or run a pilot to choose step counts.

    python -m pipelines.run_all [--scenarios 1 3 8 3r] [--seeds 0 1 2 3 4] [--finetune-seeds 0 1 2] [runner options...]

Scenarios are named by their ID: 1-8 are the proposal's scenarios; 0, 3r, 8r, s,
2b, 3b, 1k and 4k are controls (see pipelines/README.md). With no --scenarios,
everything runs except controls whose extra data doesn't exist yet (2b and 3b
need --plain-synthetic-dir, 1k and 4k need --extended-splits); those are skipped
with a message.

Writes results/<scenario>_seed<N>.json for every run, results/summary.csv (one row
per run) and results/summary_mean_std.csv (mean, std and count per scenario).
Full fine-tuning scenarios (4, 5, 8, 8r, 4k) use --finetune-seeds because they
are the expensive ones; the rest use --seeds.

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

import pipelines
from pipelines.runner import data_sources, parse_args, run

METRICS = ["test_accuracy", "test_macro_f1", "train_seconds", "train_peak_gpu_mb", "inference_ms_per_image",
           "inference_peak_gpu_mb", "main_val_accuracy", "helper_val_accuracy", "combined_val_accuracy",
           "helper_weight", "main_best_step", "helper_best_step"]
STEP_FLAGS = {"linear": "--linear-steps", "finetune": "--ft-steps", "helper": "--helper-steps"}


def scenario_id(module_name):
    """'scenario3r_linear_real_helper_real' -> '3r'."""
    return module_name.split("_")[0].removeprefix("scenario")


def sort_key(sid):
    """Numbers first, in order, each followed by its controls (3, 3b, 3r); then lettered IDs like 's'."""
    digits = "".join(ch for ch in sid if ch.isdigit())
    return (int(digits) if digits else 100, sid)


def all_scenarios():
    names = [m.name for m in pkgutil.iter_modules(pipelines.__path__) if m.name.startswith("scenario")]
    found = {scenario_id(name): importlib.import_module(f"pipelines.{name}").SCENARIO for name in names}
    return {sid: found[sid] for sid in sorted(found, key=sort_key)}


def missing_data(scenario, args):
    """Why a scenario can't run yet (its synthetic folder or extended splits are missing), or None."""
    synthetic, extended = data_sources(scenario, args)
    if synthetic and not (synthetic.is_dir() and any(p.is_dir() for p in synthetic.iterdir())):
        return f"no synthetic images in {synthetic}"
    if extended and not (extended / "train.csv").exists():
        return f"no {extended / 'train.csv'} (make it with extend_real.py)"
    return None


def write_summary(results, out_dir):
    rows = pd.DataFrame([{k: (", ".join(v) if isinstance(v, (tuple, list)) else v) for k, v in r.items()
                          if not k.startswith("val_curve") and k != "settings"} for r in results])
    rows.to_csv(out_dir / "summary.csv", index=False)

    metrics = [m for m in METRICS if m in rows and rows[m].notna().any()]
    stats = rows.groupby("name", sort=False)[metrics].agg(["mean", "std"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    stats.insert(0, "n_seeds", rows.groupby("name", sort=False).size())
    stats.reset_index().to_csv(out_dir / "summary_mean_std.csv", index=False)

    print(f"\nWrote {out_dir / 'summary.csv'} and {out_dir / 'summary_mean_std.csv'}")
    for name, row in stats.iterrows():
        std = 0.0 if pd.isna(row["test_accuracy_std"]) else row["test_accuracy_std"]
        print(f"  {name:45s} test accuracy {row['test_accuracy_mean']:.4f} ± {std:.4f}  (n={int(row['n_seeds'])})")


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
    pick.add_argument("--scenarios", type=str.lower, nargs="+", help="Scenario IDs, e.g. 1 3 8 3r 0")
    pick.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    pick.add_argument("--finetune-seeds", type=int, nargs="+", default=[0, 1, 2])
    pick.add_argument("--pilot", action="store_true")
    pick.add_argument("--tolerance", type=float, default=0.005, help="Pilot: accuracy gap that counts as levelled off")
    chosen, rest = pick.parse_known_args()
    args = parse_args(rest)
    if chosen.pilot:
        args.out_dir = args.out_dir / "pilot"

    scenarios = all_scenarios()
    unknown = [sid for sid in chosen.scenarios or [] if sid not in scenarios]
    if unknown:
        raise SystemExit(f"Unknown scenario IDs {unknown}; choose from {list(scenarios)}")
    todo = []
    for sid in chosen.scenarios or scenarios:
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
            results.append(run(scenario, argparse.Namespace(**{**vars(args), "seed": seed})))

    if chosen.pilot:
        write_pilot(results, args.out_dir, args.eval_every, chosen.tolerance)
    else:
        write_summary(results, args.out_dir)


if __name__ == "__main__":
    main()
