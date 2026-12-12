#!/usr/bin/env bash
# DataDream on our dataset. Run the steps in this order, from any folder:
#
#   bash datadream.sh install    # Python packages DataDream needs (on the GPU machine)
#   bash datadream.sh download   # CLIP ViT-B/16 and Stable Diffusion 2.1 weights into models/
#   python -m pipelines.prepare_splits ...   # splits + the real training images in data/real/seed$SEED
#   bash datadream.sh setup      # register data/splits with the DataDream code
#   bash datadream.sh train      # adapt SD 2.1 with one LoRA for the whole dataset (needs an NVIDIA GPU)
#   bash datadream.sh generate   # make $IMAGES images per class
#   bash datadream.sh collect    # copy them to data/synthetic/ with manifest.csv and generation.json
#
# For controls 2B and 3B, images from plain Stable Diffusion 2.1 (no DataDream), same prompt and count:
#   bash datadream.sh generate-plain   # no training needed; run setup first
#   bash datadream.sh collect-plain    # copy them to data/synthetic_plain/
#
# Settings, as environment variables (defaults in brackets):
#   DATASET [fungi]  SHOTS [16]  SEED [0]  EPOCHS [200]  IMAGES [200]  OVERWRITE [unset]
#   PRECISION [no]: training precision, no (fp32, as in the authors' script) or bf16 (about 2x
#   faster on an L4; frozen weights in bfloat16, the trained LoRA weights stay fp32)
# SHOTS and SEED must match the prepare_splits.py --shots and --seed you used.
set -eu
cd "$(dirname "$0")"
root=$(pwd)
dataset=${DATASET:-fungi}
shots=${SHOTS:-16}
seed=${SEED:-0}
epochs=${EPOCHS:-200}
images=${IMAGES:-200}
precision=${PRECISION:-no}
lr=0.0001
guidance=2.0
steps=50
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
    exec python -m pipelines.datadream_setup --dataset "$dataset"
    ;;
  train)
    # Settings from the authors' DataDream/bash_run.sh: batch 8, cosine schedule, 100 warmup steps.
    cd DataDream/DataDream
    exec accelerate launch datadream.py "${common[@]}" --train_text_encoder=True \
      --train_batch_size=8 --gradient_accumulation_steps=1 "--learning_rate=$lr" \
      --lr_scheduler=cosine --lr_warmup_steps=100 "--num_train_epochs=$epochs" \
      --report_to=tensorboard --is_tqdm=True "--seed=$seed" --output_dir="$root/outputs/datadream" \
      "--mixed_precision=$precision"
    ;;
  generate)
    cd DataDream/generate
    exec python generate.py "${common[@]}" --mode=datadream --is_dataset_wise_model=True \
      --n_set_split=1 --split_idx=0 --bs=10 "--seed=$seed" \
      "--datadream_lr=$lr" "--datadream_epoch=$epochs" "--n_img_per_class=$images" \
      "--guidance_scale=$guidance" "--num_inference_steps=$steps"
    ;;
  collect)
    # generate.py's output folder, built the same way generate.py builds it.
    src="outputs/generated/$dataset/sd2.1/gs${guidance}_nis${steps}/shot${shots}_seed${seed}_template1_lr${lr}_ep${epochs}_dswise/train"
    exec python -m pipelines.collect_synthetic --source "$src" ${OVERWRITE:+--overwrite} --settings \
      "dataset=$dataset" "shots=$shots" "seed=$seed" "datadream_epochs=$epochs" "datadream_lr=$lr" \
      "images_per_class=$images" "guidance_scale=$guidance" "inference_steps=$steps" sd=sd2.1 \
      "train_precision=$precision"
    ;;
  generate-plain)
    cd DataDream/generate
    exec python generate.py "--dataset=$dataset" --mode=zeroshot --n_shot=0 --n_template=1 \
      --n_set_split=1 --split_idx=0 --bs=10 "--seed=$seed" "--n_img_per_class=$images" \
      "--guidance_scale=$guidance" "--num_inference_steps=$steps"
    ;;
  collect-plain)
    src="outputs/generated/$dataset/sd2.1/gs${guidance}_nis${steps}/shot0_template1/train"
    exec python -m pipelines.collect_synthetic --source "$src" --dest data/synthetic_plain \
      ${OVERWRITE:+--overwrite} --settings mode=plain_sd "dataset=$dataset" "seed=$seed" \
      "images_per_class=$images" "guidance_scale=$guidance" "inference_steps=$steps" sd=sd2.1
    ;;
  *) echo 'Usage: bash datadream.sh install|download|setup|train|generate|collect|generate-plain|collect-plain' >&2; exit 2 ;;
esac
