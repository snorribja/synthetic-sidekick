# Pipelines

One script per experiment scenario from the proposal. Every scenario uses the same
data splits, the same synthetic images and the same CLIP ViT-B/16 backbone, and is
evaluated on the real test images.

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

**Controls.** Each copies a scenario and changes one thing, so the difference between
the pair comes from that one thing (see `documents/experiment_design.md`).

| ID | Script | Same as | What changes | Question |
|---|---|---|---|---|
| 0 | `scenario0_zeroshot.py` | 6, 7 | no training, no helper | How much does any training add? |
| 3R | `scenario3r_linear_real_helper_real.py` | 3 | helper trains on the real data instead of synthetic | Is 3's gain from synthetic images or from combining two models? |
| 8R | `scenario8r_finetune_real_helper_real.py` | 8 | helper trains on the real data instead of synthetic | The same, for full fine-tuning |
| S | `scenarios_linear_synthetic.py` | 1 | final layer trains on synthetic only | How informative are the synthetic images on their own? |
| 2B | `scenario2b_linear_mixed_plain_sd.py` | 2 | synthetic images from plain SD 2.1 (no DataDream) | Is DataDream's adaptation worth it when mixing? |
| 3B | `scenario3b_linear_real_helper_plain_sd.py` | 3 | helper on plain SD 2.1 images | The same, for the helper |
| 1K | `scenario1k_linear_real_extended.py` | 1 | more real images per class (e.g. 64) | Is a synthetic image worth as much as a real one? |
| 4K | `scenario4k_finetune_real_extended.py` | 4 | more real images per class | The same, for full fine-tuning |

2B and 3B need a second synthetic set, and 1K and 4K need extended splits; see step 5.
`run_all` skips them, with a message, until that data exists.

## Steps

Run all commands from the repository root.

1. **Splits.** Build the shared train, validation and test splits. Only classes
   present in all three splits are kept. With `--max-val-per-class 20`, whole
   observations are held out for validation until a class has 20 images, and a class
   is kept only if it gets all 20 and still has `--shots` different observations left
   for training.
   Two kinds of dataset are supported:

   - **FungiTastic** (the main dataset). 2022 observations go to train and validation,
     and 2023 observations go to test. Photos from one observation stay together.

     ```bash
     python -m pipelines.prepare_splits \
         --metadata <FungiTastic-Mini-Train.csv> <FungiTastic-Mini-Val.csv> <FungiTastic-Mini-Test.csv> \
         --image-root <val image folder> <test image folder> \
         --max-classes 30 --shots 16 --max-val-per-class 20
     ```

     `--image-root` takes every folder that holds images; each filename is looked up in
     them in order. Don't pass `FungiTastic-Mini-DNA-Test.csv`: it mixes years.

   - **One folder per class**, such as
     [Indian Food Images (2026)](https://www.kaggle.com/datasets/kashyap077/indian-food-images-for-model-fine-tuning-2026)
     (239 dishes, about 156k images, 12.9 GB, licensed CC BY-NC-SA 4.0). Each class is
     split at random: 20% test, then 20% of the rest for validation. Exact duplicate
     files and unreadable images are dropped first, so a copy of a test image can't
     end up in training.

     ```bash
     python -m pipelines.prepare_splits --image-folder <path>/Images --max-classes 30 --shots 16
     ```

   With `--shots 16`, the training split is exactly 16 images per class, taken from as
   many different observations as possible. The same 16 are linked into
   `data/real/seed<seed>/<class>/`, the folder DataDream trains on, so the generator and
   the classifier see the same real images. The prompt is saved as `data/splits/prompt.txt`
   in DataDream's own format, `a fungus photo of a {}` (or `a food photo of a {}`; set the
   word with `--domain`). Commit `data/splits/`: it records exactly which real images were used.

2. **Synthetic images** (on the GPU machine; see `CLAUDE.md` for access). From the repo root:

   ```bash
   git submodule update --init      # the DataDream code
   bash datadream.sh install        # its Python packages
   bash datadream.sh download       # CLIP and Stable Diffusion 2.1 weights
   bash datadream.sh setup          # register data/splits with DataDream
   bash datadream.sh train          # one LoRA for the whole dataset, 200 epochs
   bash datadream.sh generate       # 200 images per class
   bash datadream.sh collect        # copy to data/synthetic/<class>/
   ```

   `collect` also writes `data/synthetic/manifest.csv` (each image's class and prompt)
   and `data/synthetic/generation.json` (settings, DataDream commit, and a fingerprint of
   the real training split). Commit both. Settings such as `IMAGES=100` or `EPOCHS=100`
   are environment variables; see the top of `datadream.sh`.

3. **Pilot: choose the training lengths.** Run each scenario once with generous step
   budgets and record validation accuracy every 50 steps:

   ```bash
   python -m pipelines.run_all --pilot --linear-steps 2000 --helper-steps 2000 --ft-steps 1000
   ```

   This writes `results/pilot/pilot_curves.csv` and prints a suggested `--linear-steps`,
   `--ft-steps` and `--helper-steps`: the step where the slowest scenario of that model
   type gets within 0.5 points of its best validation accuracy, plus 20%. If it says a
   curve was still improving near the end, rerun the pilot with a longer budget. To compare
   learning rates, run the pilot once per value (e.g. `--linear-lr 1e-4`, `1e-3`, `1e-2`
   with different `--out-dir`s) and keep the best on validation, one value per model type.

4. **Scenarios.** Run every scenario over several seeds with the chosen step counts:

   ```bash
   python -m pipelines.run_all --linear-steps <N> --helper-steps <N> --ft-steps <N>
   python -m pipelines.run_all --scenarios 2 3 3r --seeds 0 1 2 3 4 5 6 ...   # more seeds where needed
   ```

   Full fine-tuning scenarios (4, 5, 8, 8R, 4K; the expensive ones) use `--finetune-seeds`
   (default 0 1 2); the others use `--seeds` (default 0–4). A single scenario can also be
   run on its own, e.g. `python -m pipelines.scenario3_linear_real_helper_synthetic --seed 0`.
   Run any script with `--help` to see every option.

5. **Extra data for controls 2B, 3B, 1K and 4K.**

   ```bash
   bash datadream.sh generate-plain   # plain SD 2.1, same prompt and count, no DataDream training
   bash datadream.sh collect-plain    # -> data/synthetic_plain/ (+ manifest.csv, generation.json)
   python -m pipelines.extend_real --shots 64 --out data/splits_real64 \
       --metadata <the same CSVs as step 1> --image-root <the same folders>
   ```

   `extend_real.py` copies the splits and adds real training images until each class has
   `--shots`: the same classes, validation and test images, and the original 16 training
   images plus new ones (from new observations first). For the 1×k curve, make several
   (e.g. `--shots 24`, `32`, `48`, each with its own `--out`) and run 1K once per folder:
   `python -m pipelines.run_all --scenarios 1k --extended-splits data/splits_real32 --out-dir results/real32`.

## What each run does

- **Batches and length.** Training runs for a fixed number of steps per model type
  (`--linear-steps`, `--ft-steps`, `--helper-steps`), not epochs, so adding synthetic data
  does not add updates. Every batch has `--real-batch` (32) real images, plus
  `--synthetic-batch` (32) synthetic images when that model uses synthetic data. The real
  part is the same in every scenario, and synthetic data is only ever added on top. Each
  source cycles through all of its images before reusing any.
- **Main model.** The model is the CLIP image encoder plus a linear head. The head starts
  from CLIP's text embeddings of the prompt in `prompt.txt`, filled in with each class name.
  In zero-shot scenarios it is used unchanged. In final-layer scenarios only the head is
  trained, on cached features. In full fine-tuning scenarios the encoder and head are
  trained together. Validation accuracy is checked before training and every
  `--eval-every` steps, and the best checkpoint is kept.
- **Helper.** The helper is an MLP (features → 256 → ReLU → classes). It trains on image
  features from the main model's encoder, after the main model is finished and frozen.
  The final prediction is `(1 - w) · p_main + w · p_helper`, where `w` is picked from
  0, 0.05, …, 1 by real validation accuracy.
- **Outputs.** Each run writes `results/<scenario>_seed<N>.json` with:
  - test accuracy and macro F1
  - training time: all training work, including feature extraction
  - peak GPU memory during training and during inference
  - inference latency per image
  - validation accuracy of the main model, the helper and the combination, the chosen
    helper weight, the best steps and the full validation curves
  - what it was made from: seed, git commit (and whether there were uncommitted changes),
    DataDream commit, a fingerprint of the split files, a fingerprint of the synthetic set
    (its `manifest.csv`), and every setting

  `run_all` also writes `results/summary.csv` (one row per run) and
  `results/summary_mean_std.csv` (mean, std and number of seeds per scenario).
  Commit your code before the final runs, so each result points at an exact commit.

All the shared code is in `common.py`, `runner.py` defines the scenario flow, and
`tracking.py` records what each result was made from.
