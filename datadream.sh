#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
shots=${SHOTS:-16}
epochs=${EPOCHS:-200}
common=(--dataset=custom --n_template=1 --fewshot_seed=seed0 "--n_shot=$shots")
case "${1:-}" in
  download)
    exec hf download sd2-community/stable-diffusion-2-1 \
      --revision bb2154823665391b4fb29b0b9cf82a198964ee05 --local-dir models/sd2.1 \
      --include model_index.json LICENSE-MODEL 'scheduler/*' 'feature_extractor/*' 'tokenizer/*' \
      '*/config.json' text_encoder/model.safetensors '*/diffusion_pytorch_model.safetensors'
    ;;
  train)
    cd DataDream/DataDream
    exec python datadream.py "${common[@]}" --train_text_encoder=True \
      --train_batch_size=1 --learning_rate=1e-4 "--num_train_epochs=$epochs" \
      --output_dir=outputs --seed=0
    ;;
  generate)
    cd DataDream/generate
    exec python generate.py "${common[@]}" --is_dataset_wise_model=True \
      --n_set_split=1 --bs=1 --datadream_lr=0.0001 "--datadream_epoch=$epochs" \
      "--n_img_per_class=${IMAGES:-20}"
    ;;
  *) echo 'Usage: bash datadream.sh download|train|generate' >&2; exit 2 ;;
esac
