# Pipelines

One script per experiment scenario: the proposal's 8 and 11 controls. Every scenario uses the same
data splits, the same synthetic images and the same CLIP ViT-B/16 backbone, and is
evaluated on the real test images.

Every scenario is a script in `pipelines/scenarios/`, named
`<main model>_<its data>[__helper_<helper data>]`:

- **Main model:** `zeroshot` (CLIP untouched), `linear` (frozen backbone, final layer
  trained), `finetune` (full fine-tuning)
- **Data:** `real` (the 16 real images per species), `synth` (DataDream images),
  `aug` (augmented copies of the real images), `extrareal` (more real images per species);
  two joined with `_` are mixed in one batch
- **Helper:** `__helper_<data>` adds the MLP helper, trained on that data

The label is the scenario's number in the proposal (1–8), or for a control the label used
in `documents/experiment_design.md` (e.g. 3C is a control for scenario 3). `run_all
--scenarios` takes names or labels.

**The proposal's 8 scenarios**

| Label | Name | Main model | Main data | Helper data |
|---|---|---|---|---|
| 1 | `linear_real` | final layer | real | — |
| 2 | `linear_real_synth` | final layer | real + synthetic | — |
| 3 | `linear_real__helper_synth` | final layer | real | synthetic |
| 4 | `finetune_real` | full fine-tuning | real | — |
| 5 | `finetune_real_synth` | full fine-tuning | real + synthetic | — |
| 6 | `zeroshot__helper_real` | zero-shot | — | real |
| 7 | `zeroshot__helper_real_synth` | zero-shot | — | real + synthetic |
| 8 | `finetune_real__helper_synth` | full fine-tuning | real | synthetic |

**Controls.** Each copies a scenario and changes one thing, so the difference between
the pair comes from that one thing.

| Label | Name | Compare with | What changes | Question |
|---|---|---|---|---|
| 0 | `zeroshot` | 6, 7, all | no training, no helper | How much does any training add? |
| S | `linear_synth` | 0, 1 | final layer trains on synthetic only | Are the synthetic images informative on their own? |
| 3C | `linear_real__helper_aug` | 3 | helper on augmented real images | Is 3's gain from synthetic images, or just from averaging in a second model? |
| 8C | `finetune_real__helper_aug` | 8 | helper on augmented real images | The same, for full fine-tuning |
| 2A | `linear_real_aug` | 2 | augmented real instead of synthetic | Is mixing synthetic better than mixing augmentation? |
| 5A | `finetune_real_aug` | 5 | augmented real instead of synthetic | The same, for full fine-tuning |
| 7A | `zeroshot__helper_real_aug` | 7 | augmented real instead of synthetic | Does synthetic help the zero-shot helper more than augmentation? |
| 1K | `linear_extrareal` | 1, 2, 3 | more real images instead of synthetic | Is a synthetic image worth as much as a real one? |
| 2AS | `linear_real_aug_synth` | 2A | DataDream images mixed in on top of augmentation | Do synthetic images add anything once the real images are augmented? |
| 3AS | `linear_real_aug__helper_synth` | 2A, 2AS | 2A plus a helper on DataDream images | The same, with the synthetic images in a helper |
| 5AS | `finetune_real_aug_synth` | 5A | DataDream images mixed in on top of augmentation | The 2AS question for full fine-tuning (5A was the best pipeline) |

The `*_aug` controls need `data/augmented` and `*_extrareal` needs extended splits; see
step 5. `run_all` skips them, with a message, until that data exists. S and 1K are
analysis runs: cheap, but optional if time runs short. 2AS, 3AS and 5AS were added on
2026-12-12, after the first full run showed augmentation beating the synthetic images; they
use augmented and DataDream images together (each adds `--synthetic-batch` images per step,
so their batches are 32 + 32 + 32).

**Removed on 2026-12-11** (to save compute; recoverable from git history):
3R and 8R (helper on the plain real images; 3C and 8C ask the same question more
strongly), 2B and 3B (plain Stable Diffusion; needed a second ~12-hour generation run),
and 4K (more real images with full fine-tuning; 1K gives the same curve cheaply).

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
   python -m pipelines.run_all --scenarios linear_real_synth linear_real__helper_synth linear_real__helper_aug \
       --seeds 0 1 2 3 4 5 6   # more seeds where needed (labels work too: --scenarios 2 3 3C)
   ```

   Full fine-tuning scenarios (`finetune_*`, the expensive ones) use `--finetune-seeds`
   (default 0 1 2); the others use `--seeds` (default 0–4). A single scenario can also be
   run on its own, e.g. `python -m pipelines.scenarios.linear_real__helper_synth --seed 0`.
   Run any script with `--help` to see every option.

   Scenarios 4, 8 and 8C fine-tune the same main model (real images only, same seed), so
   it is trained once and reused; see "What each run does".

5. **Extra data for the controls.**

   ```bash
   python -m pipelines.make_augmented     # 2A, 5A, 7A, 3C, 8C -> data/augmented/ (CPU, minutes)
   python -m pipelines.extend_real --shots 64 --out data/splits_real64 \
       --metadata <the same CSVs as step 1> --image-root <the same folders>
   ```

   `make_augmented.py` makes 200 augmented copies per class (the size of the synthetic set)
   from the 16 real training images only, with `TrivialAugmentWide`, and writes a manifest.
   The controls use them exactly where their scenario uses synthetic images, with the same
   batch sizes and steps.

   `extend_real.py` copies the splits and adds real training images until each class has
   `--shots`: the same classes, validation and test images, and the original 16 training
   images plus new ones (from new observations first). For the 1×k curve, make several
   (e.g. `--shots 24`, `32`, `48`, each with its own `--out`) and run 1K once per folder:
   `python -m pipelines.run_all --scenarios linear_extrareal --extended-splits data/splits_real32 --out-dir results/real32`.

6. **The follow-up experiments** (after the first full run; see "Next experiments"). Commit the
   code first, then on the VM, in tmux:

   ```bash
   STOP_VM=1 bash next_runs.sh 2>&1 | tee -a ~/next_runs.log
   ```

   It runs every step of "Next experiments" in order, each into its own folder under
   `results/`, and refuses to start with uncommitted changes. `STEPS="lr final"` runs only
   some steps; the script's header lists them and its other options.
   If it stops partway, start it again the same way: runs already in a results folder are
   read back, not redone (`run_all` does this; `--rerun` redoes them). It deletes saved
   fine-tuned models that nothing reuses (all but scenario 4's) and refuses to start with
   less than 6 GB free: the 49 GB disk filled up on the first attempt (2026-12-13).

## What each run does

- **Batches and length.** Training runs for a fixed number of steps per model type
  (`--linear-steps`, `--ft-steps`, `--helper-steps`), not epochs, so adding synthetic data
  does not add updates. Every batch has `--real-batch` (32) real images, plus
  `--synthetic-batch` (32) synthetic images when that model uses synthetic data. The real
  part is the same in every scenario, and synthetic data is only ever added on top. Each
  source cycles through all of its images before reusing any.
- **Loss weight of the non-real images** (`--synthetic-loss-weight w`). By default the loss
  is the mean over the whole batch, so with 32 real + 32 synthetic images each half counts
  0.5. With `w`, the loss is `(1 − w) · loss on the real images + w · loss on the others`
  (several non-real sources share `w` equally). It applies wherever a model mixes real and
  non-real images: the main model in 2, 5, 2A, … and the helper in 7 and 7A.
- **Fewer synthetic images** (`--synthetic-per-class n`). Uses the first `n` images of each
  species (file-name order), so 50 ⊂ 100 ⊂ 200.
- **Main model.** The model is the CLIP image encoder plus a linear head. The head starts
  from CLIP's text embeddings of the prompt in `prompt.txt`, filled in with each class name.
  In zero-shot scenarios it is used unchanged. In final-layer scenarios only the head is
  trained, on cached features. In full fine-tuning scenarios the encoder and head are
  trained together. Validation accuracy is checked before training and every
  `--eval-every` steps, and the best checkpoint is kept.
- **Reusing a fine-tuned model.** After full fine-tuning, the main model is saved in
  `--checkpoint-dir` (default `outputs/checkpoints/`, about 350 MB each). Its file name is a
  fingerprint of everything the training depends on: the code in `common.py` and
  `runner.py`, the split files, the main model's data (and the synthetic set's manifest if
  it uses one), the seed and the settings. A later run that would train an identical model
  loads it instead. In practice this means 4, 8 and 8C: per seed, the first of them to run
  fine-tunes and the other two load it, so they share one main model and differ only in
  the helper. A run that loads the model reports the original training's time, FLOPs and
  peak memory as its own (its costs are what it would cost alone) and records
  `main_reused_from`. The helper's random seed is reset after the main model, so it is
  the same whether that model was trained or loaded. Pass `--no-reuse-finetuned` to always
  retrain. Delete `outputs/checkpoints/` to free the space once the runs are finished.
- **Helper.** The helper is an MLP (features → 256 → ReLU → classes). It trains on image
  features from the main model's encoder, after the main model is finished and frozen.
  The final prediction is `(1 - w) · p_main + w · p_helper`, where `w` is picked from
  0, 0.05, …, 1 by real validation accuracy.
- **Outputs.** Each run writes `results/<scenario>_seed<N>.json` with:
  - test accuracy, macro F1, calibration (expected calibration error with 15 bins, and the
    mean negative log-likelihood), accuracy per species and every test prediction
  - training time: all training work, including feature extraction, and the time of each
    phase (main training, feature extraction, helper training)
  - training FLOPs, split the same way, plus validation checks and the zero-shot head,
    and the FLOPs per image of each model part (see `flops.py`)
  - peak GPU memory during training and during inference
  - inference latency and FLOPs per image
  - validation accuracy of the main model, the helper and the combination, the chosen
    helper weight, the best steps and the full validation curves
  - what it was made from: seed, git commit (and whether there were uncommitted changes),
    DataDream commit, a fingerprint of the split files, a fingerprint of the synthetic set
    (its `manifest.csv`), and every setting

  `run_all` also writes `results/summary.csv` (one row per run),
  `results/summary_mean_std.csv` (mean, std and number of seeds per scenario) and
  `results/costs.csv`: per scenario, its own training cost (FLOPs, time, memory), its
  inference cost, and the one-off cost of the image set it uses (from that set's
  `cost.json`; `bash datadream.sh cost` writes the DataDream one,
  `make_augmented.py` the augmented one). Rerun `python -m pipelines.costs` after adding a
  `cost.json` to refresh the table without rerunning anything. It also writes
  `results/per_species.csv`: test accuracy per species and scenario, mean over seeds.
- **Domain gap** (`python -m pipelines.domain_gap`). For the synthetic and augmented sets, a
  logistic regression on frozen CLIP features learns to tell their images from the real ones
  (train + val), overall and per species. Its balanced 5-fold error ε gives the proxy
  A-distance `d_A = 2(1 − 2ε)` (0: can't be told apart; 2: always can). With per-species
  results in `--results`, it adds each species' gain from synthetic images (2 − 1, 3 − 1,
  5 − 4, 8 − 4, 7 − 6) and its Spearman correlation with `d_A`. Writes
  `results/domain_gap.csv` and `domain_gap_correlation.csv`.
  Commit your code before the final runs, so each result points at an exact commit.

All the shared code is in `common.py`, `runner.py` defines the scenario flow, and
`tracking.py` records what each result was made from.

## Results

### Second run (2026-12-13): the current results

`next_runs.sh` (code at `ded25ec`): every scenario again with the final layer at lr 3e-2 for
1,600 steps (chosen by a second pilot), 5 seeds and 10 for full fine-tuning, plus the domain
gap and two sweeps. 1K did not run (wrong metadata path, now fixed).

- **`results_vm2/`**: the copied results; see `results_vm2/README.md`.
- **`documents/results_explainer.html`**: charts of every scenario, seed-by-seed
  comparisons, calibration, the sweeps, the domain gap, what is new and what to try next.

Test accuracy, mean ± std over seeds:

| | Final layer | Full fine-tuning | Zero-shot + helper |
|---|---|---|---|
| Real only | 1: 50.9 ± 0.7 | 4: 51.5 ± 1.7 | 6: 50.4 ± 1.2 |
| + synthetic, mixed | 2: 51.3 ± 0.4 | 5: 52.6 ± 1.5 | 7: 50.5 ± 0.8 |
| + synthetic, helper | 3: 51.3 ± 0.9 | 8: 52.8 ± 1.7 | — |
| + augmented, mixed | 2A: 52.8 ± 0.2 | 5A: **58.0 ± 0.9** | 7A: 51.9 ± 0.7 |
| + augmented, helper | 3C: 52.2 ± 1.2 | 8C: 54.5 ± 1.5 | — |
| + augmented and synthetic, mixed | 2AS: 53.2 ± 0.4 | 5AS: **58.5 ± 1.4** | — |
| + augmented mixed, synthetic helper | 3AS: 52.8 ± 0.2 | — | — |

Zero-shot CLIP (0) gets 17.5; the final layer on synthetic images only (S) gets 37.0.

- **Synthetic images help a little.** Paired by seed: 8 − 4 = +1.34 ± 0.40 (10 of 10 seeds);
  3 − 1 = +0.34 (4 of 5); 2 − 1 = +0.38 (3 of 5); 5 − 4 = +1.11 ± 1.97 (7 of 10).
- **Mixing vs helper ties on accuracy** (8 − 5 = +0.23 ± 1.86; 3 − 2 = −0.03 ± 0.95). For full
  fine-tuning the helper needs about half the training compute (3.5 vs 6.2 PFLOPs); for the
  final layer the cost is the same.
- **Calibration:** mixing synthetic images into fine-tuning raised the test ECE over 4 in all
  10 seeds (0.145 → 0.214); the synthetic helper lowered it in all 10 (→ 0.064).
- **Augmentation beats synthetic images in every matched pair**: 5A − 5 = +5.43 (10 of 10),
  8C − 8 = +1.69 (10 of 10), 2A − 2 = +1.49 (5 of 5), 7A − 7 = +1.45, 3C − 3 = +0.96.
- **Synthetic images add little on top of augmentation**: 5AS − 5A = +0.41 ± 1.13 (6 of 10),
  2AS − 2A = +0.45; in 3AS the helper weight was chosen as 0 in every seed.
- **Loss weight** (share of the mixed loss on synthetic images): scenario 2 gets 51.97, 52.62,
  51.28, 49.38 at w = 0.1, 0.25, 0.5, 0.75; scenario 7 gets 51.51, 51.45, 50.46, 47.67.
  A smaller weight helps, as the domain-adaptation bound predicts.
- **Number of synthetic images** (50, 100, 200 per species): 2 rises 50.20 → 50.91 → 51.28;
  3 and S stay within a point.
- **Domain gap:** proxy A-distance 2.00 for synthetic vs real (a linear probe separates them
  perfectly) and 1.99 for augmented vs real. Per species it doesn't predict the gain
  (|ρ| < 0.16, p > 0.4 for every pair).
- **Which species gain** (`python -m pipelines.species_analysis --results results_vm2/final`):
  the helper's gain on a species tracks how well the final layer trained on synthetic images
  alone (S) does on it: ρ = 0.65 for 3 − 1 and 0.68 for 8 − 4 (p < 0.001), still 0.68–0.69 with
  real-only accuracy held fixed. Mixing's gains barely do (0.19, 0.27), and helpers on augmented
  images not at all (−0.15, +0.08). Species whose synthetic images are poor (S at 2–6% for
  *Mycena galopus*, *M. leptocephala*) lose about 3 points with the helper; those with good ones
  (*Mycena crocata*, 65%) gain up to 8.5. Augmentation helps most where zero-shot CLIP is weak
  (5A − 4 vs zero-shot accuracy: ρ = −0.51, p = 0.004). Caveat: gains and properties share the
  same test images.

### First run (2026-12-12)

The first full run finished on 2026-12-12 on the GPU VM. It covers 15 scenarios (1K not run
yet), 5 seeds each and 3 for full fine-tuning. The settings came from the learning-rate pilot
in `after_generation.sh`: final layer lr 1e-2 for 1,800 steps, helper lr 1e-2 for 1,050
steps, full fine-tuning lr 2e-5 for 850 steps.

- **`results_vm/`**: the VM's `results/` folder, copied and committed (the VM's `results/` is
  git-ignored). It holds one JSON per run, `summary.csv`, `summary_mean_std.csv`, `costs.csv`
  and the three learning-rate pilots in `pilot_lr_{low,mid,high}/pilot/`. See
  `results_vm/README.md`.
- **`documents/pipeline_explainer.html`, Results tab**: a summary of the findings, a chart of
  test accuracy, comparisons between scenarios seed by seed, cost tables, the pilot and the
  caveats. Open the file in a browser and choose **Results**, or add `#results` to its URL.

Main findings (test accuracy, mean over seeds):

| | Final layer | Full fine-tuning | Zero-shot + helper |
|---|---|---|---|
| Real only | 1: 49.3 | 4: 51.6 | 6: 50.4 |
| + synthetic, mixed | 2: 49.9 | 5: 53.1 | 7: 50.5 |
| + synthetic, helper | 3: 50.1 | 8: 52.7 | — |
| + augmented, mixed | 2A: 51.6 | 5A: **59.3** | 7A: 51.9 |
| + augmented, helper | 3C: 53.0 | 8C: 54.3 | — |

Zero-shot CLIP (0) gets 17.5; the final layer trained on synthetic images only (S) gets 36.1.

- DataDream images add a little: +0.6 (2 vs 1, all 5 seeds) to +1.1 (8 vs 4, all 3 seeds).
- Mixing and a helper tie on accuracy (3 − 2 = +0.2 ± 0.6; 8 − 5 = −0.5 ± 3.1). For full
  fine-tuning, the helper is about 1.8× cheaper (3.5 vs 6.2 PFLOPs, 262 vs 393 s, 4.0 vs 6.4 GB).
- Augmented real images beat DataDream images in all 5 matched pairs (+1.5 to +6.1 points).
  They also cost no GPU compute, while the synthetic set cost about 1,619 PFLOPs once.
- Helpers trained on synthetic images get about half the weight that helpers trained on
  augmented images get (0.17–0.27 vs 0.41–0.50).

Caveats: the final-layer learning rate was the highest value tried, so those scenarios may be
under-trained. With 3 seeds, the fine-tuning comparisons 5 vs 4 and 8 vs 5 are within the seed
noise. The runs record uncommitted changes on top of commit `5bba28d`. `costs.csv` records
generation's GPU time as 0 s.

## Next experiments

The steps of `next_runs.sh` (step 6 above) all ran on 2026-12-13 except `extrareal` (1K),
whose metadata path was wrong (fixed in `97df9cf`); results in `results_vm2/`, summarised in
"Results" above.

| Step in `next_runs.sh` | What | Output |
|---|---|---|
| `cost` | Adds DataDream's GPU times to `data/synthetic/cost.json` (training 13,633 s, generation 44,247 s) | `data/synthetic/cost.json` |
| `lr` | Pilots the final layer and the helper at lr 3e-2, 1e-1 and 3e-1 and picks per model type (final layer 3e-2, 1,600 steps; helper stays 1e-2, 1,050 steps) | `pilot2_lr_*/`, `lr_choice.txt` |
| `final` | Every scenario with the chosen rates: 5 seeds, 10 for full fine-tuning; calibration and per-species accuracy | `final/` |
| `gap` | Proxy A-distance per species, joined with the per-species gains | `final/domain_gap*.csv` |
| `weight` | 2 and 7 with the synthetic share of the loss at 0.1, 0.25, 0.75; `FINETUNE_SWEEPS=1` adds 5 (not run) | `loss_weight_<w>/` |
| `subsets` | 2, 3, 7 and S with 50 and 100 synthetic images per species; `FINETUNE_SWEEPS=1` adds 5 and 8 (not run) | `synth_per_class_<n>/` |
| `extrareal` | Splits with 32 and 64 real images per species, and 1K on each | not run yet: `STEPS=extrareal bash next_runs.sh` |

Candidates after this run, with their reasoning, are in the "What to try next" section of
`documents/results_explainer.html`:

1. 1K (ready to run, about 30 min).
2. The loss-weight sweep for full fine-tuning (`FINETUNE_SWEEPS=1`), to see whether a smaller
   weight removes the calibration cost of mixing.
3. Synthetic images improved: augmented like the real ones, degraded to match the real photos'
   resolution and JPEG compression (then re-measure the gap), or filtered by correct label vs
   by realism.
4. Temperature scaling and reliability diagrams for 4, 5, 8, 8C (needs the runs redone with
   their probabilities saved). A per-species helper weight, gated by each species'
   synthetic-only accuracy on validation (see "Which species gain").
5. Fewer real images (1 and 4 per species, DataDream retrained on each): where synthetic
   images may beat augmentation. About 14 GPU-hours.

Not planned: plain Stable Diffusion (2B, 3B), which needs a second ~12 h generation run, and
4K, which 1K covers.
