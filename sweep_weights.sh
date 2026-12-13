#!/usr/bin/env bash
# Run from the VM with the original real, augmented and synthetic datasets.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f ~/ss-env/bin/activate ]]; then
  source ~/ss-env/bin/activate
fi

python -u -m pipelines.run_all --out-dir results/weights_1pct --weight-steps 101 \
  --linear-lr 0.01 --linear-steps 1800 --helper-lr 0.01 --helper-steps 1050 \
  --ft-lr 0.00002 --ft-steps 850 --scenarios \
  zeroshot__helper_real zeroshot__helper_real_aug zeroshot__helper_real_synth \
  linear_real__helper_aug linear_real__helper_synth \
  finetune_real__helper_aug finetune_real__helper_synth
