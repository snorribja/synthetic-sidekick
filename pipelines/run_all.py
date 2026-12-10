"""Run every scenario with the same splits and settings, then write results/summary.csv.

    python -m pipelines.run_all [--scenarios 1 3 8] [runner options...]
"""
import argparse
import csv
import importlib
import pkgutil

import pipelines
from pipelines.runner import parse_args, run


def all_scenarios():
    names = sorted(m.name for m in pkgutil.iter_modules(pipelines.__path__) if m.name.startswith("scenario"))
    return {int(name.split("_")[0].removeprefix("scenario")): importlib.import_module(f"pipelines.{name}").SCENARIO
            for name in names}


def main():
    pick = argparse.ArgumentParser(add_help=False)
    pick.add_argument("--scenarios", type=int, nargs="+")
    chosen, rest = pick.parse_known_args()
    args = parse_args(rest)

    scenarios = all_scenarios()
    results = [run(scenarios[n], args) for n in (chosen.scenarios or sorted(scenarios))]

    columns = list(dict.fromkeys(key for result in results for key in result))
    with open(args.out_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
