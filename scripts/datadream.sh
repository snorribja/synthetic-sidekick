#!/usr/bin/env bash
# DataDream on our dataset. Run the steps in this order, from any folder:
#
#   bash scripts/datadream.sh install    # Python packages DataDream needs (on the GPU machine)
#   bash scripts/datadream.sh download   # CLIP ViT-B/16 and Stable Diffusion 2.1 weights into models/
#   python -m pipelines.data.prepare_splits ...   # splits + the real training images in data/real/seed$SEED
#   bash scripts/datadream.sh setup      # register data/splits with the DataDream code
#   bash scripts/datadream.sh train      # adapt SD 2.1 with one LoRA for the whole dataset (needs an NVIDIA GPU)
#   bash scripts/datadream.sh generate   # make $IMAGES images per class
#   bash scripts/datadream.sh collect    # copy them to data/synthetic/ with manifest.csv and generation.json
#   bash scripts/datadream.sh cost       # FLOPs of training and generation -> data/synthetic/cost.json
#
# train and generate save their wall time, GPU and peak GPU memory in
# outputs/costs/<step>.json; the cost step adds FLOPs and writes them next to the images.
#
# Settings, as environment variables (defaults in brackets):
#   DATASET [fungi]  SHOTS [16]  SEED [0]  EPOCHS [200]  IMAGES [200]  OVERWRITE [unset]
#   PRECISION [no]: training precision, no (fp32, as in the authors' script) or bf16 (about 2x
#   faster on an L4; frozen weights in bfloat16, the trained LoRA weights stay fp32)
# SHOTS and SEED must match the prepare_splits.py --shots and --seed you used.
#   SEED_PER_CLASS [unset]: set to 1 to seed class k with SEED + 1 + k in generate (DataDream seeds
#   every class with SEED, so image i of every class starts from the same noise). Needs `setup`
#   rerun once (it adds the option to generate.py). generate writes to a folder ending in
#   _seedperclass and times itself as generate_seedperclass; collect copies to
#   data/synthetic_seedperclass/. The original images and their records are not touched.
set -eu
cd "$(dirname "$0")/.."  # the repo root (this script is in scripts/)
root=$(pwd)
dataset=${DATASET:-fungi}
shots=${SHOTS:-16}
seed=${SEED:-0}
epochs=${EPOCHS:-200}
images=${IMAGES:-200}
precision=${PRECISION:-no}
if [ "${SEED_PER_CLASS:-}" = 1 ]; then suffix=_seedperclass; export SEED_PER_CLASS; else suffix=""; unset SEED_PER_CLASS; fi
lr=0.0001
guidance=2.0
steps=50

# timed <step> <command...>: run the command and save its wall time, the GPU and its peak memory use
# (sampled every second with nvidia-smi; memory of the whole GPU) to outputs/costs/<step>.json.
timed() {
  local step=$1; shift
  mkdir -p "$root/outputs/costs"
  local log="$root/outputs/costs/$step.memory.log" smi=""
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$log" & smi=$!
  fi
  local start; start=$(date +%s)
  local status=0
  "$@" || status=$?
  local end; end=$(date +%s)
  if [ -n "$smi" ]; then kill "$smi" 2>/dev/null || true; fi
  python - "$root/outputs/costs/$step.json" "$step" "$start" "$end" "$status" "$log" <<'PY'
import json, shutil, subprocess, sys
from pathlib import Path
out, step, start, end, status, log = sys.argv[1:]
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True) \
    if shutil.which("nvidia-smi") else None
memory = [int(line) for line in Path(log).read_text().split() if line.strip().isdigit()] if Path(log).exists() else []
Path(out).write_text(json.dumps({"step": step, "seconds": int(end) - int(start), "exit_status": int(status),
    "gpu": gpu.stdout.strip().splitlines()[0] if gpu and gpu.returncode == 0 and gpu.stdout.strip() else None,
    "peak_gpu_memory_used_mb": max(memory) if memory else None}, indent=2) + "\n")
print(f"{step}: {int(end) - int(start)} s; saved to {out}")
PY
  return "$status"
}

common=(--dataset="$dataset" --n_template=1 "--fewshot_seed=seed$seed" "--n_shot=$shots")

case "${1:-}" in
  install)
    # Versions from DataDream's time (2024): diffusers 0.28+ dropped LoraLoaderMixin, which it imports,
    # and diffusers 0.27 needs huggingface_hub < 0.26. Tested on the GPU VM (torch 2.15, CUDA 13).
    exec python -m pip install -r requirements.txt fire pyyaml ftfy safetensors tensorboard \
      'diffusers==0.27.2' 'transformers==4.44.2' 'peft==0.12.0' 'accelerate==0.34.2' 'huggingface_hub[cli]==0.25.2'
    ;;
  download)
    python -c "import clip; clip.load('ViT-B/16', device='cpu', download_root='models/clip')"
    exec huggingface-cli download sd2-community/stable-diffusion-2-1 \
      --revision bb2154823665391b4fb29b0b9cf82a198964ee05 --local-dir models/sd2.1 \
      --include model_index.json --include 'scheduler/*' --include 'feature_extractor/*' \
      --include 'tokenizer/*' --include '*/config.json' --include text_encoder/model.safetensors \
      --include '*/diffusion_pytorch_model.safetensors'
    ;;
  setup)
    exec python -m pipelines.data.datadream_setup --dataset "$dataset"
    ;;
  train)
    # Settings from the authors' DataDream/bash_run.sh: batch 8, cosine schedule, 100 warmup steps.
    cd DataDream/DataDream
    timed train accelerate launch datadream.py "${common[@]}" --train_text_encoder=True \
      --train_batch_size=8 --gradient_accumulation_steps=1 "--learning_rate=$lr" \
      --lr_scheduler=cosine --lr_warmup_steps=100 "--num_train_epochs=$epochs" \
      --report_to=tensorboard --is_tqdm=True "--seed=$seed" --output_dir="$root/outputs/datadream" \
      "--mixed_precision=$precision"
    ;;
  generate)
    cd DataDream/generate
    timed "generate$suffix" python generate.py "${common[@]}" --mode=datadream --is_dataset_wise_model=True \
      --n_set_split=1 --split_idx=0 --bs=10 "--seed=$seed" \
      "--datadream_lr=$lr" "--datadream_epoch=$epochs" "--n_img_per_class=$images" \
      "--guidance_scale=$guidance" "--num_inference_steps=$steps"
    ;;
  collect)
    # generate.py's output folder, built the same way generate.py builds it.
    src="outputs/generated/$dataset/sd2.1/gs${guidance}_nis${steps}/shot${shots}_seed${seed}_template1_lr${lr}_ep${epochs}_dswise$suffix/train"
    exec python -m pipelines.data.collect_synthetic --source "$src" --dest "data/synthetic$suffix" ${OVERWRITE:+--overwrite} --settings \
      "seed_per_class=${SEED_PER_CLASS:-0}" \
      "dataset=$dataset" "shots=$shots" "seed=$seed" "datadream_epochs=$epochs" "datadream_lr=$lr" \
      "images_per_class=$images" "guidance_scale=$guidance" "inference_steps=$steps" sd=sd2.1 \
      "train_precision=$precision"
    ;;
  cost)
    exec python -m pipelines.data.synthetic_cost "--epochs=$epochs" "--images-per-class=$images" \
      "--inference-steps=$steps" "--guidance-scale=$guidance"
    ;;
  *) echo 'Usage: bash scripts/datadream.sh install|download|setup|train|generate|collect|cost' >&2; exit 2 ;;
esac
