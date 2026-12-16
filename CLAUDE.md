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
  - `scenarios/` — one script per scenario (the proposal's 8 and 11 controls), named
    `<main>_<data>[__helper_<data>]`, e.g. `linear_real__helper_synth`; see "Scenarios" below.
    `run_all.py` runs them and writes `results/summary.csv`; `--scenarios` takes names or labels (`3`, `3C`).
  - `extend_real.py` — copy of the splits with more real training images per class (for 1K and the 1×k curve).
  - `make_augmented.py` — 200 augmented copies per class of the real training images (for 2A, 5A, 7A, 3C, 8C).
  - `common.py` (data, models, training, evaluation) and `runner.py` (scenario flow and options).
  - `flops.py` — counts FLOPs per image for each model part; `runner.py` multiplies by the work each run does.
  - `domain_gap.py` — proxy A-distance between real and synthetic (or augmented) images, per species,
    joined with each species' gain from synthetic images.
  - `continual.py` — continual-learning test with frozen CLIP: species in two stages, what to keep
    of the old ones (photos, statistics, DataDream images, nothing) and how to use it; see
    `documents/experiment_design.md` section 11. Writes `results/continual/`.
  - `continual_finetune.py` — step 2 of the continual test: CLIP fine-tuned at every stage (`ft_*`) or
    at stage 1 only, then frozen (`freeze_*`); same memories. Writes `results/continual_ft/`.
  - `continual_routers.py` — better routers for continual.py's per-stage heads, on its cached features (CPU).
  - `gap_experiments.py` — real-vs-synthetic gap on cached CLIP features: is its direction shared across
    species, does a shared fix (centering, CORAL) help mixing or continual replay, and per-species
    helper weights from the helper's accuracy on the real training photos. Writes `results/gap/`.
  - `calibration_controls.py` — is the helper's calibration gain just softening? Against temperature
    scaling and blending toward uniform; `linear` (CPU) and `finetune` (GPU, scenario 4's saved models).
  - `synthetic_quality.py` — fidelity, diversity and memorization of the synthetic and augmented sets
    per species, against each species' gain. Features on GPU (cached), the rest CPU.
  - `temporal_shift.py` — drop from 2022 validation to 2023 test per configuration, from run files.
  - `drift_correction.py` — continual test with fine-tuned CLIP: move the stale stored statistics by the drift
    measured on DataDream images, new-stage photos (SDC) or one kept photo + augmentations; head and LDA; also
    whether the real-synthetic gap survives fine-tuning. Saves the stage encoders in `outputs/drift/` (GPU).
  - `lda_baselines.py` — LDA (species means + shared covariance) on part 1's split, with synthetic
    spread or a helper (CPU). `synthetic_diversity.py` — augment the DataDream images: is diversity what they lack?
  - `error_analysis.py` — who fixes which test photos (synthetic, augmentation, both), with a reseed noise floor;
    `temporal_analysis.py` — seen vs unseen months (needs FungiTastic metadata); both from run files (CPU).
  - `centring_probe.py` — synthetic-only models after removing the real-synthetic shift (shared, CORAL,
    per species): is it the gap or the content that limits the synthetic images? (CPU, cached features)
  - `make_figures.py` — paper figures in `documents/figures/` from whatever results exist.
  - `modal_app.py` (repo root) — runs these on Modal GPUs, data on the Modal volume `ss-data`.
  - `background_test.py` — is the real-vs-synthetic gap in the background or the mushroom? CLIPSeg masks,
    then d_A and linear probes on full / mushroom-only / background-only views, and mushroom size per set.
    Modal job `background`. Writes `results/background/`.
  - `seed_check.py` — DataDream images with one seed per species against the original set (shared seed),
    50 per species each: seed structure, diversity, species pairs, d_A, probes, and background_test views.
    `STEPS=seedcheck bash next_runs.sh` on the VM generates the set and runs it. Writes `results/seed_check/`.
  - `species_analysis.py` — which species gain from synthetic or augmented images, against their
    zero-shot, real-only and synthetic-only accuracy and their domain gap.
  - `synthetic_cost.py` — FLOPs of DataDream training and generation (run on the VM), written to `cost.json`
    beside each image set. `costs.py` — `results/costs.csv`: each scenario's own cost plus its data's one-off cost.
- `next_runs.sh` — runs the follow-up experiments on the VM (learning-rate pilot, final runs with
  10 fine-tuning seeds, domain gap, loss-weight sweep, synthetic subsets, 1K); see `pipelines/README.md`.
- `datadream.sh` — install, download, setup, train, generate, collect, cost. `SEED_PER_CLASS=1` seeds class k with
  seed + 1 + k (DataDream seeds every class alike) and writes to `*_seedperclass` folders and `data/synthetic_seedperclass/`. train/generate save wall time,
  GPU and peak memory in `outputs/costs/`.
- `DataDream/` — git submodule of github.com/ExplainableML/DataDream, pinned at `a71515f`.
  `datadream_setup.py` edits files inside it; those edits are generated, never commit them
  into the submodule (`git -C DataDream checkout -- .` undoes them).
- `data/splits/`, `data/splits_real*/`, and `manifest.csv` + `generation.json` + `cost.json` in `data/synthetic/`
  and `data/augmented/` — commit these.
  `data/real/` (links), synthetic images, `outputs/` (incl. saved fine-tuned models in `outputs/checkpoints/`),
  `results/` and `models/` are git-ignored.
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

## Scenarios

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
`pipelines/README.md` step 5. `run_all` skips them, with a message, until that data exists.

Measured: test accuracy, macro F1, training FLOPs and time (split by phase), peak GPU memory,
inference FLOPs and latency per image, and the one-off FLOPs and GPU time of each image set
(`results/costs.csv`).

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
  `results/costs.csv` puts both side by side, plus their sum (the cost if a scenario were run alone).
- **FLOPs as well as time.** Time depends on the GPU, data loading and whatever else runs on
  the VM; FLOPs don't, so they are the comparison that holds up across machines and papers.
  Both are reported, since FLOPs leave out data loading and memory traffic. Counted with
  PyTorch's `torch.utils.flop_counter` (2 FLOPs per multiply-add; matmul, conv, attention;
  element-wise work and the optimizer are left out, a few percent). Each part is measured
  once on one image and multiplied by the images a run processes (exact, since every image
  costs the same, and no slowdown). Counted for a run: zero-shot head (text encoder),
  main training, feature extraction, helper training, every validation check; inference
  per test image. One-off: DataDream training (VAE + text encoder + U-Net with LoRA, forward
  and backward, at 512) and generation (50 U-Net steps with guidance, VAE decoding, at 768),
  CLIP ViT-B/16 is 35.1 GFLOPs per image forward, ~106 for a
  training step. Augmentation is CPU image processing, recorded as time with 0 FLOPs; extra
  real images cost no compute.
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

- **Every comparison has a control that changes one thing.** 0 is the floor. 3C and 8C
  keep the helper but train it on augmented real images, so a win for 3 or 8 counts only if
  it beats them: combining two models with a tuned weight usually helps a little whatever
  the helper learned. 2A, 5A and 7A put augmented real images where the synthetic ones go.
  S measures the synthetic set on its own. 1K adds real images instead of synthetic (Geng
  et al.'s question: is a synthetic image worth a real one?); its splits keep the same
  classes, val, test and original 16 images, and DataDream stays on the 16. Controls with
  extra data are skipped until it exists, so the main runs never wait.
- **Controls cut on 2026-12-11 to save compute** (recoverable from git history): 3R and 8R
  (helper on the plain real images: a weaker version of 3C/8C's question), 2B and 3B
  (plain SD 2.1: a second ~12-hour generation run; "is DataDream needed?" is left out of
  the paper), 4K (full fine-tuning at several real-data sizes × 3 seeds; 1K gives the
  curve cheaply). 16 scenarios remain; S and 1K are optional analysis runs.
- **DataDream seeds every species with the same seed (found 2026-12-15).** `generate.py` calls `set_seed(seed)`
  before each class, so with one LoRA for all species image i of every species starts from the same noise:
  two species' images with one seed are as alike in CLIP as two images of one species (0.913 vs 0.918;
  0.887 for other seeds). The 6,000 images are kept as generated (all results use them); `seed_check.py`
  tests what changes with a seed per species.
- **2AS, 3AS and 5AS added on 2026-12-12.** The first full run had augmentation beating the
  synthetic images in every matched pair, so the practical question became whether synthetic
  images add anything on top of augmentation. A model can now use "augmented" and
  "synthetic" sources together; each non-real source adds `--synthetic-batch` images per step.
- **Follow-up options (2026-12-12):** `--synthetic-loss-weight` (the non-real share of a
  mixed loss; default: by batch size, i.e. 0.5) to test the domain-adaptation bound's
  prediction, and `--synthetic-per-class` (first n images per species, nested subsets).
  Every run now also records calibration (ECE, NLL), per-species accuracy and its test
  predictions. `domain_gap.py` measures the proxy A-distance per species.
- **Scenarios 4, 8 and 8C share one fine-tuned main model per seed.** All three fine-tune
  on the same real images with the same seed, so the first to run saves the model in
  `outputs/checkpoints/` and the others load it (file name = fingerprint of code, data, seed
  and settings; `--no-reuse-finetuned` retrains). With the cuts above, full fine-tuning
  runs drop from 9 to 3 per seed (4, 5, 5A), and reuse makes 4, 8 and 8C differ only in the helper (GPU training is not
  bit-for-bit repeatable, so retraining would give slightly different main models). A run
  that loads the model reports the original training's time, FLOPs and memory as its own.
  The helper's seed is reset after the main model, so it doesn't depend on trained vs loaded.
- **Augmentation controls use a fixed, saved set of augmented images, built like the
  synthetic set**: 200 per class (the synthetic count) from the 16 real training images,
  `TrivialAugmentWide` with default settings (one random operation at a random strength,
  nothing to tune) after resizing the shorter side to 256 (near CLIP's 224, so strengths
  mean what the policy intends), seed 0, with a manifest. Each control swaps it in exactly
  where its scenario uses synthetic images, same batches and steps. A fixed pool rather
  than fresh augmentation each step, so final-layer and helper training can still cache
  features, every control sees the same images, and the comparison is pool-for-pool with
  the synthetic set.

### Tracking

- `data/splits/*.csv` list every real image used (path, label, class, observation); commit them.
- `data/synthetic/manifest.csv` lists every synthetic image and its prompt;
  `generation.json` records settings, the DataDream commit and an MD5 of `train.csv`. Commit both.
- Each run writes `results/<scenario>_seed<N>.json` with the seed, git commit (and whether
  there were uncommitted changes), DataDream commit, an MD5 of the split files, an MD5 of
  the synthetic set's `manifest.csv`, every setting, the validation curves, and its FLOPs and time per phase.
  `summary.csv` has one row per run, `summary_mean_std.csv` mean ± std per scenario, `costs.csv` cost per scenario.
- `cost.json` beside each image set (`data/synthetic/`, `data/augmented/`)
  records its one-off FLOPs, time, GPU and peak memory. Commit it.
  Commit the code before final runs so results point at an exact commit.

## Status and to-do

Done and tested on small fake data (CPU): splits (both dataset types), DataDream
registration, collecting synthetic images, step-based training with real + synthetic
batches, the pilot, seeds with mean ± std, result tracking, and FLOP and time accounting
(`synthetic_cost.py` tested on a tiny random Stable Diffusion; run it for real on the VM).

Done on the VM: FungiTastic-Mini download, DataDream training (2026-12-11, 12,000 steps,
3 h 47 min on the L4), generation of 6,000 images, `collect`, `cost`, `make_augmented`, the
learning-rate pilots and the first full run of 15 scenarios (2026-12-12). Results are in
`results_vm/`, summarised in `pipelines/README.md` ("Results") and the Results tab of
`documents/pipeline_explainer.html`.

Second run (2026-12-13, `next_runs.sh` at `ded25ec`): the second learning-rate pilot,
every scenario with 5 seeds (10 for full fine-tuning), the domain gap, and the loss-weight and
synthetic-subset sweeps. Results in `results_vm2/`, summarised in `pipelines/README.md`
("Results") and `documents/results_explainer.html`. Along the way: the GPU driver had to be
rebuilt for a new kernel (dkms), and a full disk crashed one attempt, so `run_all` now reads
back finished runs and `next_runs.sh` deletes saved fine-tuned models nothing reuses.

Not done yet:
1. (Done 2026-12-15) 1K: results in `results_vm2/extrareal_32` and `_64` (16→32→64 real per species:
   50.9 → 56.9 → 61.4%), splits in `data/splits_real32/` and `real64/`. The GCP VM is deleted.
   FungiTastic metadata of the 7,229 images used is in `data/metadata/metadata_30species.csv`
   (for `temporal_analysis.py`; results in `results_cpu/temporal/`).
2. Temperature scaling and reliability diagrams (4, 5, 8, 8C). Runs save only predicted
   labels, so this needs the runs redone with their probabilities saved (GPU).
3. Further experiments: see `pipelines/README.md`, "Next experiments".
4. Look at a grid of generated images next to real ones (`real_vs_synthetic.jpg` on the VM).
