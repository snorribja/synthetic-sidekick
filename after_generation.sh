#!/usr/bin/env bash
# Wait for DataDream generation (and its collect step) to finish, then run what comes next.
# Run it on the GPU VM inside tmux, from the repo root:
#
#   tmux new -s after
#   bash after_generation.sh 2>&1 | tee -a ~/after_generation.log
#   (detach with Ctrl-b d; reattach with: tmux attach -t after)
#
# What it does, in order:
#   1. Waits until generate.py has exited and data/synthetic/manifest.csv exists (written by collect).
#      Gives up if generation stops without collect finishing within --collect-wait minutes.
#   2. bash datadream.sh cost                -> data/synthetic/cost.json
#   3. python -m pipelines.make_augmented    -> data/augmented/ (for 2A, 5A, 7A, 3C, 8C)
#   4. real_vs_synthetic.jpg: 6 species, 4 real then 4 synthetic images per row, to check by eye
#   5. The pilot at three learning-rate settings (low, mid, high), each writing
#      results/pilot_lr_<name>/pilot/pilot_suggestion.json with suggested step counts
#   Then it stops: look at the image grid and the pilot results before the full runs.
#
# Options, as environment variables:
#   FULL_RUNS=1  after the pilots, start the full runs with the mid learning rates and the step
#                counts the mid pilot suggests (skips the look at the images and pilot curves)
#   STOP_VM=1    shut the VM down when everything has finished (stops billing for the GPU;
#                start it again with gcloud compute instances start)
#   COLLECT_WAIT [30] minutes to wait for collect after generate.py exits
set -euo pipefail
cd "$(dirname "$0")"
source ~/ss-env/bin/activate 2>/dev/null || true

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
collect_wait=${COLLECT_WAIT:-30}
gen_dir=outputs/generated/fungi/sd2.1/gs2.0_nis50/shot16_seed0_template1_lr0.0001_ep200_dswise/train

finish() {
  if [ "${STOP_VM:-}" = 1 ]; then
    log "STOP_VM=1: shutting the VM down in 2 minutes (cancel with: sudo shutdown -c)"
    sudo shutdown -h +2
  fi
}

# 1. Wait for generation, then for collect.
while pgrep -f "generate.py" >/dev/null; do
  log "generation running: $(find "$gen_dir" -name '*.png' 2>/dev/null | wc -l) / 6000 images"
  sleep 600
done
log "generate.py has exited; waiting for collect (data/synthetic/manifest.csv)"
waited=0
until [ -f data/synthetic/manifest.csv ] && ! pgrep -f "collect_synthetic" >/dev/null; do
  if [ "$waited" -ge "$collect_wait" ]; then
    log "ERROR: no data/synthetic/manifest.csv $collect_wait min after generation ended."
    log "Generation may have failed. Check the generation tmux session, then run collect by hand."
    finish
    exit 1
  fi
  sleep 60
  waited=$((waited + 1))
done
n_synth=$(($(wc -l < data/synthetic/manifest.csv) - 1))
log "collect done: $n_synth synthetic images in data/synthetic/"
[ "$n_synth" -ge 6000 ] || log "WARNING: expected 6000 synthetic images, found $n_synth"

# 2-4. Cost, augmented set, image grid.
log "counting synthetic-set FLOPs"
bash datadream.sh cost
log "making the augmented set"
python -m pipelines.make_augmented
log "writing real_vs_synthetic.jpg"
python - <<'EOF'
import random
from pathlib import Path
from PIL import Image
random.seed(0)
species = sorted(p.name for p in Path('data/synthetic').iterdir() if p.is_dir())[:6]
tile, rows = 160, []
for s in species:
    real = sorted(Path('data/real/seed0', s).iterdir())[:4]
    synth = random.sample(sorted(Path('data/synthetic', s).glob('*.png')), 4)
    rows.append([Image.open(p).convert('RGB').resize((tile, tile)) for p in real + synth])
grid = Image.new('RGB', (8 * tile, len(rows) * tile), 'white')
for r, row in enumerate(rows):
    for c, im in enumerate(row):
        grid.paste(im, (c * tile, r * tile))
grid.save('real_vs_synthetic.jpg')
print('Each row: 4 real images, then 4 synthetic.', species)
EOF

# 5. Pilots: one learning rate per model type, three settings. Fine-tuned models from the
# pilots go to their own folder and are deleted afterwards (the full runs use other step counts).
for setting in "low 1e-4 5e-6" "mid 1e-3 1e-5" "high 1e-2 2e-5"; do
  read -r name lr ft_lr <<< "$setting"
  log "pilot, $name learning rates: final layer and helper $lr, fine-tuning $ft_lr"
  python -m pipelines.run_all --pilot --linear-steps 2000 --helper-steps 2000 --ft-steps 1000 \
    --linear-lr "$lr" --helper-lr "$lr" --ft-lr "$ft_lr" \
    --out-dir "results/pilot_lr_$name" --checkpoint-dir outputs/checkpoints/pilot
done
rm -rf outputs/checkpoints/pilot
log "pilots done. Best validation accuracy per scenario and setting:"
python - <<'EOF'
import pandas as pd
rows = []
for name in ("low", "mid", "high"):
    curves = pd.read_csv(f"results/pilot_lr_{name}/pilot/pilot_curves.csv")
    best = curves.groupby(["scenario", "model"])["val_accuracy"].max().rename(name)
    rows.append(best)
print(pd.concat(rows, axis=1).round(4).to_string())
EOF

if [ "${FULL_RUNS:-}" != 1 ]; then
  log "Stopping here. Check real_vs_synthetic.jpg and the pilot results, then start the full runs (README step 4)."
  finish
  exit 0
fi

# Optional: full runs with the mid setting and its suggested step counts.
read -r linear_steps helper_steps ft_steps < <(python - <<'EOF'
import json
s = json.load(open("results/pilot_lr_mid/pilot/pilot_suggestion.json"))
get = lambda k, d: s.get(k, {}).get("suggested_steps", d)
print(get("linear", 2000), get("helper", 2000), get("finetune", 1000))
EOF
)
log "full runs: --linear-steps $linear_steps --helper-steps $helper_steps --ft-steps $ft_steps (mid learning rates)"
python -m pipelines.run_all --linear-steps "$linear_steps" --helper-steps "$helper_steps" --ft-steps "$ft_steps" \
  --linear-lr 1e-3 --helper-lr 1e-3 --ft-lr 1e-5
log "full runs done: results/summary_mean_std.csv and results/costs.csv"
finish
