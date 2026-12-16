# Synthetic Sidekick: experiments, results and where they are

Status on 2026-12-16. Test accuracy and macro F1 are in %, as mean ± std over seeds (5 seeds,
or 10 for full fine-tuning), on all 4,940 test photos (2023) of the 30 species. Chance is 3.3%.

**Running now:** the seed check on the GCP VM (started 2026-12-15 22:52 EST, about 3.5 h).
See [Runs in progress](#runs-in-progress-and-how-to-get-their-results).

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
Scenario names and labels are in `CLAUDE.md` ("Scenarios").

---

## 2. Every experiment: what, where, figures

| # | Experiment | Question | Code | Results | Figure / table |
|---|---|---|---|---|---|
| 1 | **First full run** (2026-12-12) | All scenarios, first learning rates | `pipelines/run_all.py` | `results_vm/` | `documents/pipeline_explainer.html` (Results tab) |
| 2 | **Second full run** (2026-12-13), *the main results* | All 20 scenarios, 5 or 10 seeds, tuned learning rates | `next_runs.sh` (step `final`) | `results_vm2/final/` (`summary_mean_std.csv`, `per_species.csv`, `costs.csv`) | `documents/figures/scenarios.png`, `paired.png`, `cost_accuracy.png`; `documents/scenario_comparison{,_f1}.png`; `documents/seed_table*.{md,tex}`; `documents/results_explainer.html` |
| 3 | Learning-rate pilots | Which learning rate and step count per model type | `run_all --pilot` | `results_vm/pilot_lr_*`, `results_vm2/pilot2_lr_*`, `results_vm2/lr_choice.txt` | — |
| 4 | 3CS / 8CS | Helper on augmented + synthetic images | Modal job `helper_aug_synth` | `results_modal/final_cs/` (copied into `results_vm2/final/`) | in the seed tables |
| 5 | **1K: more real photos** | Is a synthetic image worth a real one? | `next_runs.sh` (step `extrareal`) | `results_vm2/extrareal_32/`, `extrareal_64/` | — |
| 6 | Loss-weight sweep | Smaller share of the loss for synthetic images? | `next_runs.sh` (step `weight`) | `results_vm2/loss_weight_*/` | `documents/figures/sweeps.png` |
| 7 | Synthetic-count sweep | 50 / 100 / 200 synthetic images per species | `next_runs.sh` (step `subsets`) | `results_vm2/synth_per_class_*/` | `documents/figures/sweeps.png` |
| 8 | **Calibration and temperature scaling** | Is the helper's better calibration just softening? | `pipelines/calibration_controls.py` | `results_modal/run5/calib_{finetune,linear}/` (and `run4/`) | `documents/figures/calibration.png`, `documents/calibration_table.tex` |
| 9 | Domain gap (d_A) | How far are synthetic images from real ones, per species? | `pipelines/domain_gap.py` | `results_vm2/final/domain_gap*.csv` | `documents/figures/gap.png` |
| 10 | Who gains | Which species gain from synthetic images? | `pipelines/species_analysis.py` | console output (numbers in `pipelines/README.md`) | — |
| 11 | **Synthetic-image quality** | Fidelity, diversity, memorization | `pipelines/synthetic_quality.py` | `results_modal/run4/quality/` | `documents/figures/quality.png`; `results_modal/run4/quality/near_copies.jpg` |
| 12 | Diversity test | Does augmenting the synthetic images close the gap? | `pipelines/synthetic_diversity.py` | `results_modal/results/diversity/` | — |
| 13 | Species similarity / separability | Does DataDream blur look-alike species? | `documents/make_similarity_figures.py` | `results_cpu/similarity/` | `documents/figures/species_similarity.png`, `separability.png` |
| 14 | Shared-direction gap and fixes | Is the gap one shared offset? Do centering or CORAL help? | `pipelines/gap_experiments.py` | `results_cpu/gap/` | — |
| 15 | Centring probe | Does removing the shift rescue synthetic-only models? | `pipelines/centring_probe.py` | `results_cpu/centring/` | — |
| 16 | LDA baselines | Classifier from species means, no training | `pipelines/lda_baselines.py` | `results_cpu/lda/` | `documents/figures/lda.png` |
| 17 | Error analysis | Which errors do synthetic or augmented images fix? | `pipelines/error_analysis.py` | `results_cpu/errors/` | `documents/figures/errors.png` |
| 18 | Temporal / seen vs unseen | Penalty for test photos from unseen habitats or months | `pipelines/temporal_analysis.py`, `temporal_shift.py` | `results_cpu/temporal/` | — |
| 19 | **Continual learning (frozen CLIP)** | Species in stages: what to keep of old species | `pipelines/continual.py`, `continual_routers.py` | `results_cpu/continual/` | `documents/figures/continual.png`, `documents/continual_explainer.html` |
| 20 | Continual learning (fine-tuned) | The same with CLIP fine-tuned per stage | `pipelines/continual_finetune.py` | `results_modal/results/continual_ft/` | `documents/figures/continual.png` |
| 21 | Drift correction | Keeping old species when the encoder drifts | `pipelines/drift_correction.py` | `results_modal/drift/` | `documents/figures/drift.png` |
| 22 | **Background vs mushroom** | Is the gap in the background or the mushroom? | `pipelines/background_test.py` | `results_modal/background/` | `results_modal/background/views.jpg` |
| 23 | Image grid | Real and synthetic side by side | `after_generation.sh` | — | `documents/real_vs_synthetic.jpg` |
| 24 | **Seed check** (running) | Do the conclusions come from DataDream's shared seed? | `pipelines/seed_check.py` (`STEPS=seedcheck bash next_runs.sh`) | on the VM: `results/seed_check/` | see section 4 |

Other documents:
- `documents/figures/pipeline.png` (method diagram);
- `documents/research_map.html`, `data_explainer.html` and `experiment_design.md` (design and reasoning);
- the costs of each image set in `data/{synthetic,augmented}/cost.json`.

Make the figures again with `python -m pipelines.make_figures`. The table and diagram scripts are
`documents/make_*.py`.

---

## 3. Baseline analysis: what the results say

### 3.1 Main results (`results_vm2/final/`)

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
     mostly softening (`results_modal/run5/calib_finetune/`). Its lasting benefit is +1.3 accuracy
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

- **They are faithful but narrow** (`results_modal/run4/quality/`, `results_modal/results/diversity/`):
  - the fidelity ratio is 1.01, i.e. images are as close to their species as new real photos;
  - only 1 in 6,000 is a near-copy of a training photo;
  - they are half as varied as real photos (within-species distance 0.08, against 0.15 real and
    0.19 augmented);
  - augmenting them doesn't help (mixing stays at 51.3), so pixel-level variety isn't what's missing.
- **They blur look-alike species** (`results_cpu/similarity/`):
  - *Mycena galopus* vs *M. leptocephala* are 0.97 similar in DataDream images, against 0.83 in
    real photos, and S gets only 2–6% on them;
  - a probe trained on synthetic images tells the 30 species apart 80.7% of the time on held-out
    synthetic images, but only 32.1% on real photos.
- **One shared offset** (`results_cpu/gap/`, `results_vm2/final/domain_gap*.csv`):
  - real vs synthetic are perfectly separable (d_A = 2.00), and the gap points the same way for
    every species (pairwise cosine 0.73, against 0.035 for random directions);
  - the size of the gap doesn't predict a species' gain (|ρ| < 0.16), but S's accuracy on a
    species predicts the helper's gain (ρ = 0.65–0.68);
  - removing the offset per species (`results_cpu/centring/`) lifts a synthetic-only probe from
    37.1 to 45.4.
- **Background vs mushroom** (`results_modal/background/`, new):
  - DataDream's main mushroom covers **8.8%** of the image, against **21%** in real photos, with
    2.4 mushrooms per image against 1.4: the images are zoomed out;
  - the background alone separates synthetic from real (d_A 1.99), and so does the mushroom alone
    (1.90);
  - **with only the mushroom visible, synthetic images help mixing more than augmentation does**
    (+3.4 vs +2.4 over real-only); with full images it's the reverse (+0.2 vs +1.4);
  - a real photo's background alone identifies the species 20% of the time (6× chance).

  So the synthetic mushrooms are informative. What DataDream doesn't reproduce is the real
  framing and habitat. (Caveat: small mushrooms are blurrier when enlarged.)
- **DataDream's shared seed** (new; this is what the seed check tests):
  - `generate.py` seeds every species with the same seed, so image *i* of each species starts from
    the same noise;
  - images of different species that share a seed are as alike as two images of one species
    (CLIP similarity 0.913 vs 0.918; 0.887 for different seeds).

### 3.3 Extensions

- **LDA from species means** (`results_cpu/lda/`): 54.4 without training, against 50.9 for the
  linear probe. Synthetic images don't improve it (54.2), and mixing them into the means hurts (51.8).
- **Continual learning, frozen CLIP** (`results_cpu/continual/`, 2 stages):
  - keeping per-species feature statistics (60 KB) gives 48.5, close to keeping every real photo
    (50.6, 14.6 MB) and better than keeping the DataDream images (41.2, 19 MB);
  - a classifier from frozen means (LDA) gets 54.2 and doesn't forget, even over 5 stages
    (`results_modal/drift/`: `lda_frozen`).
- **Continual learning, fine-tuned** (`results_modal/results/continual_ft/`): fine-tuning at every
  stage forgets old species (ft_none: 1.6% on old species). Synthetic replay keeps 27–33%; real
  photos keep 43–48%.
- **Temporal** (`results_cpu/temporal/`): test photos from habitats not seen in training are 3–8
  points harder in every trained scenario (zero-shot shows no penalty).

### 3.4 Caveats to state in the report

- The conclusions are about **DataDream as configured**: one LoRA for all species, its own prompt,
  guidance 2.0, one image set, and a shared seed (being tested now).
- Gains and per-species properties are measured on the same test photos.
- With 5 or 10 seeds, differences under about 1 point (e.g. 5 vs 4, 8 vs 5) are within the noise;
  see the seed tables for which comparisons hold seed by seed.

---

## 4. Runs in progress and how to get their results

### Seed check on the GCP VM (started 2026-12-15 22:52 EST)

**What it does:**
- generates 50 DataDream images per species with a different seed per species, all other settings
  unchanged (~3.1 h);
- compares them with images 0–49 of the original set (`seed_check.py`, ~30–40 min);
- shuts the VM down (`STOP_VM=1`).

It should finish around **02:30–03:15 EST on 2026-12-16**.

| | |
|---|---|
| VM | `synthetic-sidekick-gpu-us`, zone `us-central1-b`, project `synthetic-sidekick` |
| Log in as | **`Avani`** (capital A); the repo is `/home/Avani/synthetic-sidekick`. `avani` is an empty account. |
| Session | `tmux` session `seed`; log in `~/seedcheck.log` |
| New images | `outputs/generated/.../shot16_seed0_template1_lr0.0001_ep200_dswise_seedperclass/train/`, collected to `data/synthetic_seedperclass/` |
| Results | `results/seed_check/` on the VM |

**Check progress** (from your laptop):
```bash
gcloud compute ssh Avani@synthetic-sidekick-gpu-us --project=synthetic-sidekick \
  --zone=us-central1-b --tunnel-through-iap
# then, on the VM:
tail -f ~/seedcheck.log                    # Ctrl-C to stop watching
find ~/synthetic-sidekick/outputs/generated -path '*seedperclass*' -name '*.png' | wc -l   # out of 1,500
tmux attach -t seed                        # watch it live; detach with Ctrl-b then d
```
If the VM shows as `TERMINATED` (`gcloud compute instances list --project=synthetic-sidekick`),
the run has finished and shut the VM down.

**Get the results** once it's done. The VM must be running to copy files:
```bash
gcloud compute instances start synthetic-sidekick-gpu-us --project=synthetic-sidekick --zone=us-central1-b
mkdir -p results_vm3 data/synthetic_seedperclass
V=Avani@synthetic-sidekick-gpu-us:/home/Avani
O="--project=synthetic-sidekick --zone=us-central1-b --tunnel-through-iap"
gcloud compute scp --recurse $V/synthetic-sidekick/results/seed_check results_vm3/ $O
gcloud compute scp $V/synthetic-sidekick/data/synthetic_seedperclass/manifest.csv data/synthetic_seedperclass/ $O
gcloud compute scp $V/synthetic-sidekick/data/synthetic_seedperclass/generation.json data/synthetic_seedperclass/ $O
gcloud compute scp $V/synthetic-sidekick/outputs/costs/generate_seedperclass.json results_vm3/seed_check/ $O
gcloud compute scp $V/seedcheck.log results_vm3/seed_check/ $O
gcloud compute instances stop synthetic-sidekick-gpu-us --project=synthetic-sidekick --zone=us-central1-b
```
- If `start` fails with `ZONE_RESOURCE_POOL_EXHAUSTED` (no free L4), retry later. Or, in the
  Console, **Edit** the stopped VM: **General purpose**, then **E2**, then **e2-standard-4**, then
  **Save**. Copying needs no GPU. Switch it back to **GPUs**, **NVIDIA L4**, **g2-standard-4**
  afterwards.
- Then commit `results_vm3/` and the two `data/synthetic_seedperclass/` files.

**What to look at first:**
- `results_vm3/seed_check/views_new/views.jpg`: are the layouts now different across species?
- `seed_check_images.csv`: `sim_other_species_same_seed` should fall to the level of
  `sim_other_species_other_seed`.
- `seed_check_tests.csv`: new − old for synthetic-only, mixing and helper.

**How to read it:**
- If accuracy barely changes, the shared seed is a footnote and the conclusions stand.
- If it improves clearly, report the seed as a limitation and a finding. Don't rerun the
  fine-tuning experiments.

**If it fails:** read `~/seedcheck.log` on the VM. Running `STEPS=seedcheck bash next_runs.sh`
again skips generation once `data/synthetic_seedperclass/manifest.csv` exists.

### Getting new code onto the VM

The VM can't pull from GitHub (no credentials). Send commits as a bundle from your laptop:
```bash
git bundle create /tmp/avani.bundle <VM's commit>..Avani    # VM's commit: git log -1 on the VM
gcloud compute scp /tmp/avani.bundle Avani@synthetic-sidekick-gpu-us:~/avani.bundle \
  --project=synthetic-sidekick --zone=us-central1-b --tunnel-through-iap
# on the VM:
cd ~/synthetic-sidekick && git pull --ff-only ~/avani.bundle Avani
```

### Modal (for jobs that need no Stable Diffusion)

Jobs are defined in `modal_app.py` (`JOBS`):
```bash
ss-env/bin/modal run --detach modal_app.py --job <job> --gpu L4     # e.g. background
ss-env/bin/modal app list                                           # running / stopped
ss-env/bin/modal volume get ss-data results/<job folder> results_modal/
```
Commit the code first: each run records the commit and whether `pipelines/` had uncommitted changes.

---

## 5. Housekeeping

- `results_modal/{diversity,drift,run5}/` are untracked duplicates of the committed
  `results_modal/results/...`; they can be deleted.
- `CLAUDE.md` "Not done yet" is out of date: temperature scaling is done
  (`calibration_controls.py`), and so is the image grid.
- The old VM `synthetic-sidekick-gpu` (northamerica-northeast2-b) is stopped. It still costs disk
  storage; delete it once you're sure nothing on it is needed.
