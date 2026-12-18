# Synthetic Sidekick: experiments, results and where they are

Status on 2026-12-16. Test accuracy and macro F1 are in %, as mean ± std over seeds (5 seeds,
or 10 for full fine-tuning), on all 4,940 test photos (2023) of the 30 species. Chance is 3.3%.

---

## 1. Setup in one paragraph

CLIP ViT-B/16 classifies 30 FungiTastic-Mini species from **16 real photos per species** (2022
observations). Validation uses 20 photos per species and the test uses every 2023 photo. Extra
data is added on top of the real photos, never in place of them:
- **synthetic:** 200 DataDream images per species (one LoRA for all species, SD 2.1, guidance 2.0);
- **augmented:** 200 TrivialAugment copies of the real photos;
- **extra real:** 32 or 64 real photos per species.

There are three main models: **zero-shot** (CLIP unchanged), **final layer** (a linear probe on
frozen CLIP) and **full fine-tuning**. Extra data is either **mixed** into the main model's
batches or given to a **helper** MLP whose probabilities are averaged with the main model's.
Scenario names and labels are in `pipelines/README.md`.

---

## 2. Every experiment: what, where, figures

| # | Experiment | Question | Code | Results | Figure / table |
|---|---|---|---|---|---|
| 1 | **First full run** (2026-12-12) | All scenarios, first learning rates | `pipelines/run_all.py` | `results_archive/run1_vm/` | `documents/explainers/pipeline_explainer.html` (Results tab) |
| 2 | **Second full run** (2026-12-13), *the main results* | All 20 scenarios, 5 or 10 seeds, tuned learning rates | `scripts/next_runs.sh` (step `final`) | `results_archive/run2_vm/final/` (`summary_mean_std.csv`, `per_species.csv`, `costs.csv`) | `documents/figures/scenarios.png`, `paired.png`, `cost_accuracy.png`; `documents/figures/scenario_comparison{,_f1}.png`; `documents/tables/seed_table*.{md,tex}`; `documents/explainers/results_explainer.html` |
| 3 | Learning-rate pilots | Which learning rate and step count per model type | `run_all --pilot` | `results_archive/run1_vm/pilot_lr_*`, `results_archive/run2_vm/pilot2_lr_*`, `results_archive/run2_vm/lr_choice.txt` | — |
| 4 | 3CS / 8CS | Helper on augmented + synthetic images | Modal job `helper_aug_synth` | `results_archive/modal/final_cs/` (copied into `results_archive/run2_vm/final/`) | in the seed tables |
| 5 | **1K: more real photos** | Is a synthetic image worth a real one? | `scripts/next_runs.sh` (step `extrareal`) | `results_archive/run2_vm/extrareal_32/`, `extrareal_64/` | — |
| 6 | Loss-weight sweep | Smaller share of the loss for synthetic images? | `scripts/next_runs.sh` (step `weight`) | `results_archive/run2_vm/loss_weight_*/` | `documents/figures/sweeps.png` |
| 7 | Synthetic-count sweep | 50 / 100 / 200 synthetic images per species | `scripts/next_runs.sh` (step `subsets`) | `results_archive/run2_vm/synth_per_class_*/` | `documents/figures/sweeps.png` |
| 8 | **Calibration and temperature scaling** | Is the helper's better calibration just softening? | `pipelines/analysis/calibration_controls.py` | `results_archive/modal/run5/calib_{finetune,linear}/` (and `run4/`) | `documents/figures/calibration.png`, `documents/tables/calibration_table.tex` |
| 9 | Domain gap (d_A) | How far are synthetic images from real ones, per species? | `pipelines/analysis/domain_gap.py` | `results_archive/run2_vm/final/domain_gap*.csv` | `documents/figures/gap.png` |
| 10 | Who gains | Which species gain from synthetic images? | `pipelines/analysis/species_analysis.py` | console output (numbers in `pipelines/README.md`) | — |
| 11 | **Synthetic-image quality** | Fidelity, diversity, memorization | `pipelines/analysis/synthetic_quality.py` | `results_archive/modal/run4/quality/` | `documents/figures/quality.png`; `results_archive/modal/run4/quality/near_copies.jpg` |
| 12 | Diversity test | Does augmenting the synthetic images close the gap? | `pipelines/analysis/synthetic_diversity.py` | `results_archive/modal/diversity/` | — |
| 13 | Species similarity / separability | Does DataDream blur look-alike species? | `documents/scripts/make_similarity_figures.py` | `results_archive/cpu/similarity/` | `documents/figures/species_similarity.png`, `separability.png` |
| 14 | Shared-direction gap and fixes | Is the gap one shared offset? Do centering or CORAL help? | `pipelines/analysis/gap_experiments.py` | `results_archive/cpu/gap/` | — |
| 15 | Centring probe | Does removing the shift rescue synthetic-only models? | `pipelines/analysis/centring_probe.py` | `results_archive/cpu/centring/` | — |
| 16 | LDA baselines | Classifier from species means, no training | `pipelines/analysis/lda_baselines.py` | `results_archive/cpu/lda/` | `documents/figures/lda.png` |
| 17 | Error analysis | Which errors do synthetic or augmented images fix? | `pipelines/analysis/error_analysis.py` | `results_archive/cpu/errors/` | `documents/figures/errors.png` |
| 18 | Temporal / seen vs unseen | Penalty for test photos from unseen habitats or months | `pipelines/analysis/temporal_analysis.py`, `temporal_shift.py` | `results_archive/cpu/temporal/` | — |
| 19 | **Continual learning (frozen CLIP)** | Species in stages: what to keep of old species | `pipelines/continual/frozen.py`, `continual/routers.py` | `results_archive/cpu/continual/` | `documents/figures/continual.png`, `documents/explainers/continual_explainer.html` |
| 20 | Continual learning (fine-tuned) | The same with CLIP fine-tuned per stage | `pipelines/continual/finetune.py` | `results_archive/modal/continual_ft/` | `documents/figures/continual.png` |
| 21 | Drift correction | Keeping old species when the encoder drifts | `pipelines/continual/drift.py` | `results_archive/modal/drift/` | `documents/figures/drift.png` |
| 22 | **Background vs mushroom** | Is the gap in the background or the mushroom? | `pipelines/analysis/background_test.py` | `results_archive/modal/background/` | `results_archive/modal/background/views.jpg` |
| 23 | Image grid | Real and synthetic side by side | `scripts/after_generation.sh` | — | `documents/figures/real_vs_synthetic.jpg` |
| 24 | **Seed check** | Do the conclusions come from DataDream's shared seed? | `pipelines/analysis/seed_check.py` (`STEPS=seedcheck bash scripts/next_runs.sh`) | `results_archive/run3_vm/seed_check/` | — |

Other documents:
- `documents/figures/pipeline.png` (method diagram);
- `documents/explainers/data_explainer.html` and `documents/experiment_design.md` (design and reasoning);
- the costs of each image set in `data/{synthetic,augmented}/cost.json`.

Make the figures again with `python -m pipelines.analysis.make_figures`. The table and diagram scripts are
`documents/scripts/make_*.py`.

---

## 3. Baseline analysis: what the results say

### 3.1 Main results (`results_archive/run2_vm/final/`)

| | Final layer | Full fine-tuning | Zero-shot + helper |
|---|---|---|---|
| Real only | **1:** 50.9 ± 0.7 | **4:** 51.5 ± 1.7 | **6:** 50.4 ± 1.2 |
| + synthetic, mixed | 2: 51.3 ± 0.4 | 5: 52.6 ± 1.4 | 7: 50.5 ± 0.8 |
| + synthetic, helper | 3: 51.3 ± 0.8 | 8: 52.8 ± 1.7 | — |
| + augmented, mixed | 2A: 52.8 ± 0.2 | 5A: **58.0 ± 0.8** | 7A: 51.9 ± 0.7 |
| + augmented, helper | 3C: 52.2 ± 1.2 | 8C: 54.5 ± 1.5 | — |
| + augmented & synthetic, mixed | 2AS: 53.2 ± 0.4 | 5AS: **58.4 ± 1.4** | — |
| + augmented & synthetic, helper | 3CS: 53.9 ± 0.5 | 8CS: 55.1 ± 1.4 | — |
| + more real photos (1K) | 32/species: 56.9; 64/species: 61.4 | — | — |

Reference points: zero-shot (0) gets 17.5, and the final layer trained on synthetic images only (S) gets 37.0.

1. **Synthetic images help a little.** Paired by seed: 8 − 4 = +1.3 (10 of 10 seeds),
   5 − 4 = +1.1 (7 of 10), 2 − 1 and 3 − 1 = +0.3 to +0.4. They don't help the zero-shot helper (7 vs 6).
2. **Augmentation beats synthetic images in every matched pair:** 5A − 5 = +5.4 (10 of 10),
   8C − 8 = +1.7, 2A − 2 = +1.5, 7A − 7 = +1.5, 3C − 3 = +1.0. Synthetic images add little on top
   of augmentation (5AS − 5A = +0.4, 6 of 10 seeds).
3. **More real photos beat both:** 16 → 32 real photos per species gives +6.0, against +0.4 for 200
   synthetic images.
4. **Mixing vs helper ties on accuracy** (8 − 5 = +0.2; 3 − 2 = 0.0). With full fine-tuning, the
   helper needs about half the training compute (3.5 vs 6.2 PFLOPs; 419 vs 744 s; 4.0 vs 6.6 GB).
5. **Calibration** (expected calibration error, ECE; lower is better):
   - Mixing synthetic images makes the fine-tuned model overconfident (ECE 0.145 → 0.214). The
     synthetic helper lowers ECE (→ 0.064, in 10 of 10 seeds).
   - **However, temperature scaling the real-only model does better still (0.046) at no cost**, and
     temperature scaling the helper doesn't help further (0.072). The helper's calibration gain is
     mostly softening (`results_archive/modal/run5/calib_finetune/`). Its lasting benefit is +1.3 accuracy
     without mixing's overconfidence.
   - Final-layer models stay well calibrated (0.016 to 0.047). The zero-shot helpers don't (0.16 to 0.26).
6. **Cost:** the synthetic set cost 1,619 PFLOPs and 16.1 GPU-hours once
   (`data/synthetic/cost.json`); augmentation costs no GPU time. Inference cost is the same in
   every scenario (35.1 GFLOPs per image).
7. **Sweeps:**
   - A smaller loss share for synthetic images helps mixing: scenario 2 at w = 0.25 gives 52.6,
     against 51.3 at the default 0.5 and 49.4 at 0.75.
   - 50 → 200 synthetic images per species adds about 1 point to mixing, and under 1 point to the
     helper and to S.

### 3.2 Why synthetic images help less

- **They are faithful but narrow** (`results_archive/modal/run4/quality/`, `results_archive/modal/diversity/`):
  - the fidelity ratio is 1.01, i.e. images are as close to their species as new real photos;
  - only 1 in 6,000 is a near-copy of a training photo;
  - they are half as varied as real photos (within-species distance 0.08, against 0.15 real and
    0.19 augmented);
  - augmenting them doesn't help (mixing stays at 51.3), so pixel-level variety isn't what's missing.
- **They blur look-alike species** (`results_archive/cpu/similarity/`):
  - *Mycena galopus* vs *M. leptocephala* are 0.97 similar in DataDream images, against 0.83 in
    real photos, and S gets only 2–6% on them;
  - a probe trained on synthetic images tells the 30 species apart 80.7% of the time on held-out
    synthetic images, but only 32.1% on real photos.
- **One shared offset** (`results_archive/cpu/gap/`, `results_archive/run2_vm/final/domain_gap*.csv`):
  - real vs synthetic are perfectly separable (d_A = 2.00), and the gap points the same way for
    every species (pairwise cosine 0.73, against 0.035 for random directions);
  - the size of the gap doesn't predict a species' gain (|ρ| < 0.16), but S's accuracy on a
    species predicts the helper's gain (ρ = 0.65–0.68);
  - removing the offset per species (`results_archive/cpu/centring/`) lifts a synthetic-only probe from
    37.1 to 45.4.
- **Background vs mushroom** (`results_archive/modal/background/`, new):
  - DataDream's main mushroom covers **8.8%** of the image, against **21%** in real photos, with
    2.4 mushrooms per image against 1.4: the images are zoomed out;
  - the background alone separates synthetic from real (d_A 1.99), and so does the mushroom alone
    (1.90);
  - **with only the mushroom visible, synthetic images help mixing more than augmentation does**
    (+3.4 vs +2.4 over real-only); with full images it's the reverse (+0.2 vs +1.4);
  - a real photo's background alone identifies the species 20% of the time (6× chance).

  So the synthetic mushrooms are informative. What DataDream doesn't reproduce is the real
  framing and habitat. (Caveat: small mushrooms are blurrier when enlarged.)
- **DataDream's shared seed doesn't explain it** (`results_archive/run3_vm/seed_check/`):
  - `generate.py` seeds every species with the same seed, so image *i* of each species starts from
    the same noise; images of different species that share a seed are as alike as two images of
    one species (CLIP similarity 0.912 vs 0.917; 0.886 for different seeds);
  - 50 images per species regenerated with one seed per species remove that link (0.885, the
    different-seed level), but nothing else changes: diversity 0.083 → 0.084, fidelity 1.01,
    species-pair structure (ρ with real 0.71 → 0.70), d_A 2.00;
  - the probes are unchanged within the noise (new − old: synthetic-only +0.1, mixing +0.1,
    helper −0.04, 5 seeds). The Mycena pair is a little less merged (0.97 → 0.93; real 0.83),
    and synthetic-only accuracy on *M. galopus* rises from 2% to 15%;
  - so the shared seed is a footnote: the conclusions stand.

### 3.3 Extensions

- **LDA from species means** (`results_archive/cpu/lda/`): 54.4 without training, against 50.9 for the
  linear probe. Synthetic images don't improve it (54.2), and mixing them into the means hurts (51.8).
- **Continual learning, frozen CLIP** (`results_archive/cpu/continual/`, 2 stages):
  - keeping per-species feature statistics (60 KB) gives 48.5, close to keeping every real photo
    (50.6, 14.6 MB) and better than keeping the DataDream images (41.2, 19 MB);
  - a classifier from frozen means (LDA) gets 54.2 and doesn't forget, even over 5 stages
    (`results_archive/modal/drift/`: `lda_frozen`).
- **Continual learning, fine-tuned** (`results_archive/modal/continual_ft/`): fine-tuning at every
  stage forgets old species (ft_none: 1.6% on old species). Synthetic replay keeps 27–33%; real
  photos keep 43–48%.
- **Temporal** (`results_archive/cpu/temporal/`): test photos from habitats not seen in training are 3–8
  points harder in every trained scenario (zero-shot shows no penalty).

### 3.4 Caveats to state in the report

- The conclusions are about **DataDream as configured**: one LoRA for all species, its own prompt,
  guidance 2.0 and one image set. Its shared seed was tested and changes nothing measurable.
- Gains and per-species properties are measured on the same test photos.
- With 5 or 10 seeds, differences under about 1 point (e.g. 5 vs 4, 8 vs 5) are within the noise;
  see the seed tables for which comparisons hold seed by seed.
