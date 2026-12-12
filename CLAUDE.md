# Synthetic Sidekick

Course project (proposal: `documents/NNDL_Project_Proposal.pdf`). Central question: is
synthetic data more effective when **mixed into fine-tuning** or **isolated in a helper
model**, in accuracy and compute cost, compared with fine-tuning on real data alone?
Backbone: OpenAI CLIP ViT-B/16. Synthetic images: Stable Diffusion 2.1 adapted with
DataDream (Kim et al., 2024). Main dataset: FungiTastic (Picek et al., 2025).

## Layout

- `pipelines/` — everything for the experiments; see `pipelines/README.md` for the steps.
  - `prepare_splits.py` — builds `data/splits/` and links the real training images into `data/real/seed<N>/`.
  - `datadream_setup.py` — registers our dataset inside the DataDream code and writes its `local.yaml` files.
  - `collect_synthetic.py` — copies generated images to `data/synthetic/` and writes `manifest.csv` and `generation.json`.
  - `scenario1_*.py` … `scenario8_*.py` — one script per scenario; `run_all.py` runs them and writes `results/summary.csv`.
  - Controls: `scenario0_*`, `scenario3r_*`, `scenario8r_*`, `scenarios_*` (S), `scenario2b_*`, `scenario3b_*`,
    `scenario1k_*`, `scenario4k_*`. `run_all --scenarios` takes these IDs (e.g. `1 3 3r 0`).
  - `extend_real.py` — copy of the splits with more real training images per class (for 1K/4K and the 1×k curve).
  - `common.py` (data, models, training, evaluation) and `runner.py` (scenario flow and options).
- `datadream.sh` — install, download, setup, train, generate, collect; generate-plain and collect-plain for 2B/3B.
- `DataDream/` — git submodule of github.com/ExplainableML/DataDream, pinned at `a71515f`.
  `datadream_setup.py` edits files inside it; those edits are generated, never commit them
  into the submodule (`git -C DataDream checkout -- .` undoes them).
- `data/splits/`, `data/splits_real*/`, and `manifest.csv` + `generation.json` in `data/synthetic/` and
  `data/synthetic_plain/` — commit these.
  `data/real/` (links), synthetic images, `outputs/`, `results/` and `models/` are git-ignored.
- `dataloader.py` — the earlier loader with a random split; the pipelines do not use it.

Run everything from the repo root, e.g. `python -m pipelines.run_all`. Local Python env: `ss-env/`.

## GPU machine

The local machine is an Apple M1 (16 GB, no NVIDIA GPU): fine for code and small tests,
not for DataDream training/generation or full fine-tuning. Use the GCP VM:

```bash
brew install --cask gcloud-cli   # once
gcloud auth login                # once, opens a browser
gcloud compute ssh synthetic-sidekick-gpu \
  --project=synthetic-sidekick \
  --zone=northamerica-northeast2-b \
  --tunnel-through-iap
```

## The 8 scenarios

| # | Main model | Main model data | Helper data |
|---|---|---|---|
| 1 | frozen backbone, final layer | real | — |
| 2 | frozen backbone, final layer | real + synthetic | — |
| 3 | frozen backbone, final layer | real | synthetic |
| 4 | full fine-tuning | real | — |
| 5 | full fine-tuning | real + synthetic | — |
| 6 | zero-shot | — | real |
| 7 | zero-shot | — | real + synthetic |
| 8 | full fine-tuning | real | synthetic |

Measured: test accuracy, macro F1, training time, peak GPU memory, inference latency.

## Controls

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

Still planned, not built: augmentation controls 2A, 5A, 7A and augmented-real helpers 3C, 8C
(`documents/experiment_design.md`).

## Decisions and why

### Data

- **FungiTastic (Mini subset) is the main dataset; Indian Food Images (2026) is optional.**
  FungiTastic is what the proposal specifies; its split by year and observation is a harder,
  more realistic test with no leakage between splits; and it is fine-grained, so CLIP's
  zero-shot accuracy is low and synthetic data has room to help. CLIP likely already
  recognises many Indian dishes, which would compress differences between scenarios; that
  dataset is web-scraped (near-duplicates can leak across splits; only exact duplicates are
  removed) and has no observations or years, so it gets a random split per class.
- **Splits: 2022 observations → train/val, 2023 → test; photos of one observation stay
  together; only species present in all three splits are kept.** As in the proposal.
- **About 30 species, chosen at random among eligible ones** (`--max-classes 30`). Enough
  classes for a meaningful task; few enough that DataDream, generation and 8 scenarios fit
  the compute budget. Random choice avoids cherry-picking easy species.
- **16 real training images per species, spread across observations** (`--shots 16`).
  Synthetic data helps most when real data is scarce, and 16 matches DataDream's setting.
  Spreading over observations gives 16 different specimens, not 16 photos of one.
- **DataDream trains on exactly the classifier's real training images.** This is what
  "adapted through DataDream using only real training images" means: the generator never
  sees more real data than the classifier (no leakage) nor less.
- **Validation: exactly 20 real images per species** (`--max-val-per-class 20`), the same
  number for each species. It selects epochs and the helper weight; too few is noisy, uneven
  counts bias selection toward common species. Whole observations are held out until a
  species has 20 images, and a species is eligible only if it reaches 20 and keeps 16
  different observations for training. (Holding out a fixed 20% of observations left half
  the chosen species with ≤10 validation images and some with only 6–10 training specimens.)
  On FungiTastic-Mini, 48 species qualify.
- **Test: all 2023 images of the chosen species.** Report accuracy and macro F1 (species
  counts are unbalanced).

### Synthetic data

- **One DataDream LoRA for the whole dataset (dataset-wise), not one per species.** It costs
  one training run instead of 30, avoids overfitting a LoRA on 16 images, and lets species
  share what they have in common (fungi, forest floor); DataDream reports it as at least as
  good on most datasets.
- **DataDream settings follow the authors' script:** LoRA on U-Net and text encoder,
  batch 8, lr 1e-4, cosine schedule, 100 warmup steps, 200 epochs; generation with
  guidance scale 2.0 (low, for variety) and 50 steps.
- **200 synthetic images per species, generated once and reused by every synthetic
  scenario (2, 3, 5, 7, 8).** Gains flatten as the count rises (DataDream used ~500); 200
  keeps generation to a few GPU-hours. Reusing one set means differences between scenarios
  come from how the data is used, not from different images.
- **Prompt: `a fungus photo of a {species}`, the Latin name exactly as in FungiTastic,
  everywhere** (DataDream training, generation, CLIP zero-shot head; saved in
  `data/splits/prompt.txt`). This is DataDream's own one-template format ("a {word}photo
  of a {class}", no full stop). Identical wording keeps the name-to-appearance link that
  DataDream learns; the text-encoder LoRA teaches Stable Diffusion the Latin names.

### Training and comparison

- **Synthetic data is added on top of all the real training data, never swapped in for it.**
  This matches the research question (does adding synthetic data help?), and keeps every
  scenario on the same 16 real images per species so that mixing vs helper (2 vs 3, 5 vs 8)
  differ only in how the same synthetic images are used.
- **Same number of training steps within each model type** (`--linear-steps`,
  `--ft-steps`, `--helper-steps`), not epochs. Otherwise scenarios with synthetic data get
  more updates, and a gain could just be extra training.
- **Every batch = 32 real images, plus 32 synthetic when that model uses synthetic data**
  (`--real-batch`, `--synthetic-batch`). The real part is identical across scenarios, so
  each sees the real images equally often and synthetic data is purely added (the "add,
  don't replace" decision applied to batches). Plain concatenation would make mixed batches
  ~93% synthetic; a fixed batch of 16+16 would halve real exposure and weaken the baseline.
  Mixed steps cost more, and that extra cost is the true cost of mixing.
- **Step counts come from a pilot on validation** (`run_all --pilot`): the step where the
  slowest scenario of a model type gets within 0.5 points of its best validation accuracy,
  plus 20%. Overshooting is cheap because the best validation checkpoint is kept.
  Expected scale (unmeasured): final layer/helper ~2,000 steps, full fine-tuning ~500–1,000.
- **One learning rate per model type**, chosen on validation in the pilot, never tuned
  per scenario (that adds noise without changing the comparison).
- **Compute is reported in two parts:** the one-off synthetic cost (DataDream training +
  generation, shared by all synthetic scenarios) and each scenario's own training cost.
- **Main model = CLIP image encoder + linear head initialised from the prompt's text
  embeddings.** Zero-shot uses it as is; final-layer scenarios train only the head on cached
  features; full fine-tuning trains encoder and head (AdamW, lr 1e-5, cosine). The epoch with
  the best real validation accuracy is kept.
- **Helper = MLP (features → 256 → ReLU → classes) on features from the main model's own
  frozen encoder**, trained after the main model is finished. In scenario 8 that is the
  fine-tuned encoder (side-tuning style; one encoder pass serves both). The proposal does
  not pin this down; switching to original-CLIP features is a small change if preferred.
- **Combination: `(1 − w)·p_main + w·p_helper`, w from 0, 0.05, …, 1, chosen on real
  validation accuracy; ties go to the smaller w.**
- **Seeds: 5 for the cheap scenarios (1, 2, 3, 6, 7), 3 for full fine-tuning (4, 5, 8);
  reported as mean ± std.** A seed changes initialisation and batch order, not the 16 real
  images or the synthetic set (retraining DataDream per seed is too expensive; note this in
  the write-up). If two scenarios you compare differ by less than about one std, add seeds
  for just those.

- **Every comparison has a control that changes one thing.** 0 is the floor. 3R and 8R
  keep the helper but train it on the same real data, so a win for 3 or 8 counts only if it
  beats them: combining two models with a tuned weight usually helps a little whatever the
  helper learned. S measures the synthetic set on its own. 2B and 3B (plain SD 2.1, same
  prompt and count) test whether DataDream's adaptation matters. 1K and 4K add real images
  instead of synthetic (Geng et al.'s question: is a synthetic image worth a real one?);
  their splits keep the same classes, val, test and original 16 images, and DataDream stays
  on the 16. Controls with extra data are skipped until it exists, so the main runs never wait.
- **DataDream's `generate.py` rejects its own plain mode** (`assert mode == "datadream" and
  n_shot >= 1`); `datadream_setup.py` rewrites the check so `generate-plain` works.

### Tracking

- `data/splits/*.csv` list every real image used (path, label, class, observation); commit them.
- `data/synthetic/manifest.csv` lists every synthetic image and its prompt;
  `generation.json` records settings, the DataDream commit and an MD5 of `train.csv`. Commit both.
- Each run writes `results/<scenario>_seed<N>.json` with the seed, git commit (and whether
  there were uncommitted changes), DataDream commit, an MD5 of the split files, an MD5 of
  the synthetic set's `manifest.csv`, every setting, and the validation curves.
  `summary.csv` has one row per run, `summary_mean_std.csv` mean ± std per scenario.
  Commit the code before final runs so results point at an exact commit.

## Status and to-do

Done and tested on small fake data (CPU): splits (both dataset types), DataDream
registration, collecting synthetic images, step-based training with real + synthetic
batches, the pilot, seeds with mean ± std, and result tracking.

Not done yet:
1. Download FungiTastic-Mini on the GPU VM (steps in `rundatasets_README.md`). The metadata
   columns were checked on 2026-12-11 and match the code; the image folder layout was not
   (`--image-root` takes several folders in case each split has its own).
2. First real DataDream run: package versions are unpinned (`diffusers`, `peft`,
   `transformers`), so the first run may need pins; measure training and generation time.
3. Look at a grid of generated images next to real ones before running the scenarios.
4. Pilot (`run_all --pilot`, plus a few learning rates) to fix the step counts, then the full runs.
5. Controls 0, 3R, 8R, S, 2B, 3B, 1K, 4K are built (tested on fake data); 2B/3B need
   `generate-plain` + `collect-plain` on the VM, 1K/4K need `extend_real.py`.
6. Still planned in `documents/experiment_design.md`: augmentation controls (2A, 5A, 7A,
   3C, 8C), synthetic subsets, calibration, per-species accuracy, unknown-species detection,
   forgetting (problem statement and rationale are there too).
