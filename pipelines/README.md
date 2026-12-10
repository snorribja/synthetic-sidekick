# Pipelines

One script per experiment scenario from the proposal. Every scenario uses the same
data splits, the same synthetic images and the same CLIP ViT-B/16 backbone, and is
evaluated on the real 2023 test images.

| # | Script | Main model | Main model data | Helper data |
|---|--------|------------|-----------------|-------------|
| 1 | `scenario1_linear_real.py` | frozen backbone, final layer | real | none |
| 2 | `scenario2_linear_mixed.py` | frozen backbone, final layer | real + synthetic | none |
| 3 | `scenario3_linear_real_helper_synthetic.py` | frozen backbone, final layer | real | synthetic |
| 4 | `scenario4_finetune_real.py` | full fine-tuning | real | none |
| 5 | `scenario5_finetune_mixed.py` | full fine-tuning | real + synthetic | none |
| 6 | `scenario6_zeroshot_helper_real.py` | zero-shot | none | real |
| 7 | `scenario7_zeroshot_helper_mixed.py` | zero-shot | none | real + synthetic |
| 8 | `scenario8_finetune_real_helper_synthetic.py` | full fine-tuning | real | synthetic |

## Steps

Run all commands from the repository root.

1. **Splits.** Build the shared FungiTastic splits. 2022 observations go to train and
   validation, and 2023 observations go to test. Photos from one observation stay
   together, and only species present in all three splits are kept.

   ```bash
   python -m pipelines.prepare_splits --metadata <FungiTastic CSVs> --image-root <image folder> \
       --out data/splits --export-train-dir data/real [--max-species N]
   ```

   `--export-train-dir` links only the real **training** images into `<species>/<image>`
   folders, so DataDream can be adapted without seeing validation or test images.

2. **Synthetic images.** Adapt Stable Diffusion 2.1 with DataDream on `data/real` and
   generate images with `datadream.sh`. Put the output in `data/synthetic/<species>/`.
   Folder names must match the species names; underscores count as spaces.

3. **Scenarios.** Run one scenario:

   ```bash
   python -m pipelines.scenario3_linear_real_helper_synthetic
   ```

   Or run all of them and write `results/summary.csv`:

   ```bash
   python -m pipelines.run_all                # all 8
   python -m pipelines.run_all --scenarios 1 3 8
   ```

   Run any script with `--help` to see the options: paths, epochs, learning rates and batch sizes.

## What each run does

- **Main model.** The model is the CLIP image encoder plus a linear head. The head starts
  from CLIP's text embeddings of the prompt "a photo of {species}, a type of fungus."
  In zero-shot scenarios it is used unchanged. In final-layer scenarios only the head is
  trained, on cached features. In full fine-tuning scenarios the encoder and head are
  trained together. In every case the epoch with the best real validation accuracy is kept.
- **Helper.** The helper is an MLP (features → 256 → ReLU → classes). It trains on image
  features from the main model's encoder, after the main model is finished and frozen.
  The final prediction is `(1 - w) · p_main + w · p_helper`, where `w` is picked from
  0, 0.05, …, 1 by real validation accuracy.
- **Outputs.** Each run writes `results/<scenario>.json` with the following fields:
  - test accuracy and macro F1
  - training time: all training work, including feature extraction
  - peak GPU memory during training and during inference
  - inference latency per image
  - validation accuracy of the main model, the helper and the combination
  - the chosen helper weight

All the shared code is in `common.py`, and `runner.py` defines the scenario flow.
