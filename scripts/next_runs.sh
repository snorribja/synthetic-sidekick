#!/usr/bin/env bash
# The experiments after the first full run (see pipelines/README.md, "Next experiments").
# Run it on the GPU VM inside tmux, from the repo root, after committing the code:
#
#   tmux new -s next
#   STOP_VM=1 bash scripts/next_runs.sh 2>&1 | tee -a ~/next_runs.log
#   (detach with Ctrl-b d; reattach with: tmux attach -t next)
#
# Steps, in order (each writes its own folder under results/; choose with STEPS="lr final ..."):
#   cost      add DataDream's GPU times to data/synthetic/cost.json (they were missing)
#   lr        pilot the final layer and helper at higher learning rates (3e-2, 1e-1, 3e-1) and pick,
#             per model type, the best of those and the first run's 1e-2   -> results/pilot2_lr_*/
#   final     every scenario again with the chosen rates: 5 seeds, 10 for full fine-tuning,
#             including the new 2AS, 3AS, 5AS                               -> results/final/
#   gap       proxy A-distance per species, joined with the per-species gains -> results/final/domain_gap*.csv
#   weight    scenarios 2 and 7 with the synthetic images' share of the loss at 0.1, 0.25, 0.75
#             (0.5 is the default, in results/final)                        -> results/loss_weight_<w>/
#   subsets   2, 3, 7 and S with 50 and 100 synthetic images per species (200 is in results/final)
#                                                                            -> results/synth_per_class_<n>/
#   extrareal control 1K with 32 and 64 real images per species             -> results/extrareal_<k>/
#   seedcheck (not run by default) DataDream images with a different seed per species, 50 per
#             species (~3 h), against images 0-49 of the original set: frozen-CLIP checks and the
#             mushroom/background views                                    -> results/seed_check/
#
# About 7 hours in all on the L4, most of it the 10 seeds of full fine-tuning in "final".
#
# Options, as environment variables:
#   STEPS        which steps to run, default all but seedcheck: "cost lr final gap weight subsets extrareal"
#   SEED_IMAGES  images per species for seedcheck, default 50
#   FT_SEEDS     seeds for full fine-tuning in "final", default "0 1 2 3 4 5 6 7 8 9"
#   SEEDS        seeds for everything else, default "0 1 2 3 4"
#   FINETUNE_SWEEPS=1  also run "weight" and "subsets" for full fine-tuning (5, 8), 3 seeds; ~2 h more
#   STOP_VM=1    shut the VM down at the end
#   ALLOW_DIRTY=1  run even with uncommitted changes (the results then don't point at an exact commit)
set -euo pipefail
cd "$(dirname "$0")/.."  # the repo root (this script is in scripts/)
source ~/ss-env/bin/activate 2>/dev/null || true

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
finish() {
  if [ "${STOP_VM:-}" = 1 ]; then
    log "STOP_VM=1: shutting the VM down in 2 minutes (cancel with: sudo shutdown -c)"
    sudo shutdown -h +2
  fi
}

steps=${STEPS:-cost lr final gap weight subsets extrareal}
seeds=${SEEDS:-0 1 2 3 4}
ft_seeds=${FT_SEEDS:-0 1 2 3 4 5 6 7 8 9}
want() { [[ " $steps " == *" $1 "* ]]; }

# Settings for full fine-tuning: unchanged from the first run (its pilot chose lr 2e-5, 850 steps).
FT=(--ft-lr 2e-5 --ft-steps 850)
gen_dir=outputs/generated/fungi/sd2.1/gs2.0_nis50/shot16_seed0_template1_lr0.0001_ep200_dswise/train
fungi=~/datasets/FungiTastic
meta=$fungi/FungiTastic-Mini  # the CSVs sit beside the val/ and test/ image folders

# DataDream's own files are edited by datadream_setup.py and never committed, so changes inside
# the submodule don't count (tracking.py records them separately as datadream_modified).
if [ -n "$(git status --porcelain --untracked-files=no --ignore-submodules=dirty)" ] && [ "${ALLOW_DIRTY:-}" != 1 ]; then
  echo "Uncommitted changes: commit them first so every result points at an exact commit"
  echo "(or run with ALLOW_DIRTY=1)."
  git status --short --untracked-files=no
  exit 1
fi
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "No GPU: PyTorch can't see CUDA (check nvidia-smi). Everything would run on the CPU, ~100x slower."
  exit 1
fi
# Each fully fine-tuned model saved in outputs/checkpoints/ is 345 MB, and a full disk crashed the
# first attempt (2026-12-13). Only scenario 4's (finetune_real_seed*) are loaded again, by 8 and 8C;
# the others (5, 5A, 5AS and the sweeps) are never reused, so they are deleted after each batch.
prune_checkpoints() {
  find outputs/checkpoints -maxdepth 1 -type f \( -name '*.tmp' -o \( -name 'finetune_*.pt' ! -name 'finetune_real_seed*' \) \) \
    -delete 2>/dev/null || true
}
prune_checkpoints
free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
if [ "$free_gb" -lt 6 ]; then
  echo "Only ${free_gb} GB free on the disk; ~6 GB are needed (up to 14 fine-tuned models of 345 MB at once in \"final\", plus results)."
  echo "Free some space first: du -sh ~/* outputs/* | sort -h"
  exit 1
fi
log "code at $(git rev-parse --short HEAD); steps: $steps; ${free_gb} GB free"
log "runs already in a results folder are read back, not redone"
trap finish EXIT  # from here on, shut down at the end (or on an error) if STOP_VM=1

# ---------------------------------------------------------------- cost
if want cost; then
  log "cost: adding DataDream's GPU times to data/synthetic/cost.json"
  # Training took 3:47:13 (dd_train.log, 2026-12-11); generation is timed from its image files.
  extra=()
  [ -d "$gen_dir" ] && extra=(--seconds-from-images "generate=$gen_dir")
  python -m pipelines.data.synthetic_cost --times-only --seconds train=13633 "${extra[@]}"
fi

# ---------------------------------------------------------------- lr
# The first pilot's best rate (1e-2) was the highest tried, for both the final layer and the helper.
linear_lr=1e-2; linear_steps=1800; helper_lr=1e-2; helper_steps=1050
if want lr; then
  for lr in 3e-2 1e-1 3e-1; do
    out=results/pilot2_lr_$lr
    if [ -f "$out/pilot/pilot_suggestion.json" ]; then log "lr: $out exists, skipping"; continue; fi
    log "lr: pilot at $lr"
    python -m pipelines.run_all --pilot --scenarios 1 2 2A 3 3C S 6 7 7A \
      --linear-lr "$lr" --helper-lr "$lr" --linear-steps 2000 --helper-steps 2000 "${FT[@]}" --out-dir "$out"
  done
fi
if [ -f results/pilot2_lr_3e-2/pilot/pilot_suggestion.json ]; then
  # Per model type: the rate whose pilot has the highest mean best validation accuracy over the same
  # scenarios, and the step count that pilot suggested. The first run's 1e-2 pilot is included.
  python - > results/lr_choice.txt <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
runs = {"1e-2": Path("results/pilot_lr_high/pilot")}
if not runs["1e-2"].exists():
    runs["1e-2"] = Path("results_archive/run1_vm/pilot_lr_high/pilot")
runs.update({lr: Path(f"results/pilot2_lr_{lr}/pilot") for lr in ("3e-2", "1e-1", "3e-1")})
runs = {lr: d for lr, d in runs.items() if (d / "pilot_curves.csv").exists()}
names = set(pd.read_csv(runs["3e-2"] / "pilot_curves.csv")["scenario"])
picked = []
for stage, default_steps in (("linear", 1800), ("helper", 1050)):
    scores = {}
    for lr, d in runs.items():
        c = pd.read_csv(d / "pilot_curves.csv")
        c = c[(c["model"] == stage) & c["scenario"].isin(names)]
        scores[lr] = c.groupby("scenario")["val_accuracy"].max().mean()
    best = max(scores, key=scores.get)
    suggestion = json.loads((runs[best] / "pilot_suggestion.json").read_text())
    steps = suggestion.get(stage, {}).get("suggested_steps", default_steps)
    print(f"{stage}: " + ", ".join(f"{lr} {s:.4f}" for lr, s in scores.items()) + f" -> {best}, {steps} steps",
          file=sys.stderr)
    picked += [best, str(steps)]
print(" ".join(picked))
PY
  read -r linear_lr linear_steps helper_lr helper_steps < results/lr_choice.txt
fi
log "final layer lr $linear_lr, $linear_steps steps; helper lr $helper_lr, $helper_steps steps"
CHEAP=(--linear-lr "$linear_lr" --linear-steps "$linear_steps" --helper-lr "$helper_lr" --helper-steps "$helper_steps")

# ---------------------------------------------------------------- final
if want final; then
  log "final: every scenario, seeds $seeds (full fine-tuning: $ft_seeds)"
  # 1K is run in "extrareal", once per amount of real images.
  scenarios=$(python -c "
from pipelines.run_all import all_scenarios
print(' '.join(s.label for s in all_scenarios().values() if s.real_set != 'extended'))")
  # shellcheck disable=SC2086
  python -m pipelines.run_all --scenarios $scenarios --seeds $seeds --finetune-seeds $ft_seeds \
    "${CHEAP[@]}" "${FT[@]}" --out-dir results/final
  prune_checkpoints
fi

# ---------------------------------------------------------------- gap
if want gap; then
  log "gap: proxy A-distance per species"
  python -m pipelines.analysis.domain_gap --results results/final --out results/final/domain_gap.csv
fi

# ---------------------------------------------------------------- weight
if want weight; then
  for w in 0.1 0.25 0.75; do
    log "weight: synthetic share of the loss $w"
    # shellcheck disable=SC2086
    python -m pipelines.run_all --scenarios 2 7 --seeds $seeds --synthetic-loss-weight "$w" \
      "${CHEAP[@]}" "${FT[@]}" --out-dir "results/loss_weight_$w"
    if [ "${FINETUNE_SWEEPS:-}" = 1 ]; then
      python -m pipelines.run_all --scenarios 5 --finetune-seeds 0 1 2 --synthetic-loss-weight "$w" \
        "${CHEAP[@]}" "${FT[@]}" --out-dir "results/loss_weight_${w}_finetune"
      prune_checkpoints
    fi
  done
fi

# ---------------------------------------------------------------- subsets
if want subsets; then
  for n in 50 100; do
    log "subsets: $n synthetic images per species"
    # shellcheck disable=SC2086
    python -m pipelines.run_all --scenarios 2 3 7 S --seeds $seeds --synthetic-per-class "$n" \
      "${CHEAP[@]}" "${FT[@]}" --out-dir "results/synth_per_class_$n"
    if [ "${FINETUNE_SWEEPS:-}" = 1 ]; then
      python -m pipelines.run_all --scenarios 5 8 --finetune-seeds 0 1 2 --synthetic-per-class "$n" \
        "${CHEAP[@]}" "${FT[@]}" --out-dir "results/synth_per_class_${n}_finetune"
      prune_checkpoints
    fi
  done
fi

# ---------------------------------------------------------------- extrareal
if want extrareal; then
  roots=()
  for d in "$fungi"/FungiTastic-Mini/{train,val,test}/500p; do [ -d "$d" ] && roots+=("$d"); done
  for k in 32 64; do
    if [ ! -f "data/splits_real$k/train.csv" ]; then
      log "extrareal: building data/splits_real$k"
      python -m pipelines.data.extend_real --shots "$k" --out "data/splits_real$k" \
        --metadata "$meta/FungiTastic-Mini-Train.csv" "$meta/FungiTastic-Mini-Val.csv" "$meta/FungiTastic-Mini-Test.csv" \
        --image-root "${roots[@]}"
    fi
    log "extrareal: 1K with $k real images per species"
    # shellcheck disable=SC2086
    python -m pipelines.run_all --scenarios 1K --seeds $seeds --extended-splits "data/splits_real$k" \
      "${CHEAP[@]}" "${FT[@]}" --out-dir "results/extrareal_$k"
  done
fi

# ---------------------------------------------------------------- seedcheck
if want seedcheck; then
  n=${SEED_IMAGES:-50}
  python -m pipelines.data.datadream_setup --dataset fungi  # adds the SEED_PER_CLASS option to generate.py
  if [ -f data/synthetic_seedperclass/manifest.csv ]; then
    log "seedcheck: data/synthetic_seedperclass already collected, not generating again"
  else
    log "seedcheck: generating $n images per species, one seed per species (~$((n * 30 * 15 / 2 / 3600)) h)"
    SEED_PER_CLASS=1 IMAGES=$n bash scripts/datadream.sh generate
    SEED_PER_CLASS=1 IMAGES=$n bash scripts/datadream.sh collect
  fi
  log "seedcheck: comparing with images 0-$((n - 1)) of data/synthetic"
  python -m pipelines.analysis.seed_check --new-dir data/synthetic_seedperclass --per-class "$n" --views \
    --train-device cuda --num-workers 4
fi

log "all done. Results under results/; copy them back with gcloud compute scp --recurse."
