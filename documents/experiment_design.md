# Experiment design: decisions and rationale

This note records what we decided about the experiment design and why, written as the work
went on. Everything in sections 5–7 was run except unknown-species detection and the forgetting
benchmarks (section 7, items 3–4). Results are in `documents/experiments_summary.md`;
the scenarios and how to run them are in `pipelines/README.md`.

## 1. Problem statement

Fine-grained image recognition usually has very few labeled real images, and labeling
more needs experts. Fungi are a typical case: telling species apart takes a mycologist,
and many species are rare. Text-to-image models adapted to a domain (here Stable
Diffusion 2.1 adapted with DataDream) can generate as many extra training images as we
want, but those images differ from real photos in systematic ways. The open question is
how to use them:

- **Mixing** them into fine-tuning is the default. It can pull the model toward
  generator artifacts, and it makes every retraining more expensive.
- **Isolating** them in a small helper model keeps the main model trained on real data
  only. The helper's output is blended in with a weight chosen on real validation data,
  so if synthetic data doesn't help, the weight goes to 0.

**Research question:** when real labeled data is scarce, is it better to mix synthetic
images into fine-tuning or to keep them in a separate helper model, considering both
accuracy and compute, compared with training on real data alone?

A sceptic will ask whether synthetic data is just expensive data augmentation. The
controls in section 5 are there to answer that.

## 2. Dataset: FungiTastic, not Indian Food

- **Room to improve.** Fungi species are fine-grained, so CLIP's zero-shot accuracy is
  low. If CLIP already recognises the classes (likely for popular Indian dishes), every
  scenario ends up within a few points of the others, inside the variation between
  seeds, and we can't tell them apart.
- **No leakage between splits.** FungiTastic splits by year (2022 observations for
  training and validation, 2023 for testing) and keeps all photos of one observation in
  the same split. The Indian Food set is scraped from the web, so near-duplicates can
  end up in both training and test.
- **No contamination.** CLIP was trained on web images and may have seen the Indian
  Food test images. FungiTastic's 2023 citizen-science photos are newer.

Indian Food stays an optional contrast experiment: if synthetic data helps one dataset
and not the other, that shows when to use it.

## 3. Real data: 16 images per species

- 30 species chosen at random from those present in train, validation and test with at
  least 16 training images: **480 real training images in total**.
- `prepare_splits.py` picks the 16 from each species' 2022 training observations,
  taking one photo per observation in turn. With 16 or more observations, that gives 16
  different mushrooms rather than many photos of the same one.
- **DataDream trains on exactly these 480 images** (`scripts/datadream.sh` passes
  `--n_shot=16` and points DataDream at the linked images). It does not sample its own.
  The generator and the classifier see the same real data: no leakage and no unfair
  advantage.

## 4. Synthetic data: 200 images per species (~6,000 total)

The synthetic pool is much larger than the real one (6,000 vs 480). That's intended:

- **The batch fixes the balance, not the pool size.** A batch is the group of images
  used in one training step. Every batch is 32 real + 32 synthetic, so the model always
  trains on equal amounts of each. Over 2,000 steps each real image is seen ~133 times
  and each synthetic image ~11 times. Putting everything in one pile instead would make
  batches ~93% synthetic.
- **Variety is the point.** Synthetic images are meant to add poses, lighting and
  backgrounds the 16 real photos don't show. A small pool would mostly repeat them.
- **Some synthetic images are flawed.** A large pool spreads the flaws thin. With a
  small pool, each flawed image is seen many times and the model can learn its flaws.
- **The helper in scenarios 3 and 8 trains on synthetic images only.** With few images
  per species it would just memorise them.
- **It's in line with the literature.** DataDream used 500 per class with 16 real images.
- **We test it rather than assume it.** The 50/100/200 subset runs (section 6) show
  whether 200 is needed.

How often each image is seen, at the planned step counts (to be fixed by the pilot):

| Model | Scenarios | Steps | Batch | Views per real image | Views per synthetic image |
|---|---|---|---|---|---|
| Final layer, real | 1 | 2,000 | 32 real | ~133 | — |
| Final layer, mixed | 2 | 2,000 | 32 real + 32 synth | ~133 | ~11 |
| Full fine-tuning, real | 4 | 1,000 | 32 real | ~67 | — |
| Full fine-tuning, mixed | 5 | 1,000 | 32 real + 32 synth | ~67 | ~5 |
| Helper, real | 6 | 2,000 | 32 real | ~133 | — |
| Helper, real + synthetic | 7 | 2,000 | 32 real + 32 synth | ~133 | ~11 |
| Helper, synthetic | 3, 8 | 2,000 | 32 synth | — | ~11 |

The synthetic-only helper sees 32 images per step while mixed models see 64. It is
cheaper per step; we keep it that way and state it in the write-up.

## 5. Scenarios

The labels below (1–8, and 0, 3C, 2A, … for controls) are kept as each scenario's label
in the code. The scripts have descriptive names, e.g. 3 is `linear_real__helper_synth`
and 3C is `linear_real__helper_aug`; the full table is in `pipelines/README.md`.

### Original 8 (implemented)

| # | Main model | Main data | Helper data |
|---|---|---|---|
| 1 | final layer | real | — |
| 2 | final layer | real + synthetic | — |
| 3 | final layer | real | synthetic |
| 4 | full fine-tuning | real | — |
| 5 | full fine-tuning | real + synthetic | — |
| 6 | zero-shot | — | real |
| 7 | zero-shot | — | real + synthetic |
| 8 | full fine-tuning | real | synthetic |

### Controls

Built: 0, S, 1K, 2A, 5A, 7A, 3C, 8C (see `pipelines/README.md`).

**Cut on 2026-12-11 to save compute** (still in git history if wanted later): 3R and 8R
(helper on the plain real images, a weaker version of the C question), 2B and 3B (plain
Stable Diffusion, which needs a second ~12-hour generation run), and 4K (full fine-tuning
at several real-data sizes × 3 seeds; 1K gives the same curve cheaply).

Each control copies a scenario exactly and changes one ingredient, so a difference
between the pair comes from that ingredient. A control is named after the scenario it
controls.

**A: augmentation instead of synthetic.** The synthetic images are replaced by
TrivialAugment copies of the real images (random rotations, colour and contrast
changes, etc.; `torchvision.transforms.TrivialAugmentWide`, which has no settings to
tune). Batch size, steps and compute stay the same.

| # | Same as | Question |
|---|---|---|
| 2A | 2 | Does mixing in synthetic images beat mixing in augmented real images? |
| 5A | 5 | Same, with full fine-tuning |
| 7A | 7 | Does synthetic data help the zero-shot helper more than augmentation? |

**C: helper trained on augmented real images instead of synthetic.**

| # | Same as | Question |
|---|---|---|
| 3C | 3 | Does a synthetic helper beat an ordinary second head? |
| 8C | 8 | Same, with full fine-tuning |

These matter most for the central question. Combining two models with a tuned weight
usually adds a little accuracy whatever the helper was trained on. Without 3C and 8C, a
win for scenario 3 or 8 could just come from having two models.

**0: zero-shot CLIP alone (built).** No training and no helper: the floor for every
scenario, and the base that 6 and 7 add a helper to.

**Implementation (built).** Final-layer scenarios train on cached CLIP features, so
augmentation can't be applied during training. `pipelines/data/make_augmented.py` saves a
fixed pool of augmented images instead: 200 per species (exactly the synthetic count;
12–13 copies of each of the 16 real training images), `TrivialAugmentWide` with default
settings after resizing the shorter side to 256, seed 0, with a manifest like the
synthetic set's. The A and C controls use this pool wherever their scenario uses
synthetic images (`synthetic_set="augmented"`, path `--augmented-dir`), with the same
batch sizes and steps, so the same pool also serves 5A and 8C (full fine-tuning).

**Shared fine-tuned model (built).** Scenarios 4, 8 and 8C all fine-tune the main model on
the same real images. Per seed it is trained once, saved, and loaded by the other two
(`runner.py`, `--checkpoint-dir`), so 8 and 8C differ from 4 only in the helper, and from
each other only in the helper's data. Each run still reports the full cost of the
fine-tuning, as if it ran alone. Full fine-tuning runs: 3 per seed (4, 5, 5A).

## 6. Analysis runs

| Run | Setup | Why |
|---|---|---|
| S | final layer trained on synthetic only, tested on real | Measures how much real-world information the synthetic images contain. This is an analysis run; the baseline is still scenario 1. |
| 1×k (`extend_real.py` + scenario 1K) | scenario 1 with 32 and 64 real images per species | Accuracy vs real images, so results can be stated as "200 synthetic images ≈ X real images" |
| 2/3 × n | scenarios 2 and 3 with 50 and 100 synthetic images per species (subsets of the same set) | Whether more synthetic images keep helping. No new generation needed. |

## 7. Evaluation beyond accuracy

Already measured: test accuracy, macro F1, training FLOPs and time, peak GPU memory,
inference FLOPs and latency, and the one-off FLOPs and GPU time of each image set
(`results/costs.csv`). Added:

1. **Calibration:** expected calibration error (ECE) and negative log-likelihood.
   Scenarios 3 and 6–8 mix probabilities from two models, so how trustworthy the
   probabilities are matters.
2. **Accuracy for each species**, grouped by how common the species is in the test set
   and by CLIP's zero-shot accuracy on it. Shows where synthetic data helps.
3. **Unknown-species detection (not run):** AUROC for telling our 30 species from 2023 images of
   species we didn't choose, using maximum softmax probability. A fixed sample (e.g.
   2,000 images) goes in `data/splits/ood.csv`.
4. **Forgetting (scenarios 4, 5, 8 only; not run):** zero-shot accuracy of the fine-tuned image
   encoder with the original text encoder on Flowers102 and DTD, compared with original
   CLIP. Frozen-backbone scenarios can't forget. New question: does mixing synthetic
   data make forgetting worse or better?

## 8. Comparisons in the paper

1. **Does synthetic data help?** 1 vs 2 and 3; 4 vs 5 and 8; 6 vs 7.
2. **Is it more than augmentation?** 2 vs 2A, 5 vs 5A, 7 vs 7A.
3. **Mixing or a separate helper?** 2 vs 3 and 5 vs 8, read together with 3C and 8C so
   the helper gets credit only for what combining two models wouldn't give anyway.
4. **What is a synthetic image worth?** The 1×k curve, plus the compute cost of each
   scenario (one-off synthetic cost reported separately).

## 9. Statistical practice

- Write the hypotheses down before running, e.g. "the synthetic helper beats the
  augmented-real helper (3 vs 3C)" and "mixing synthetic beats mixing augmentation at
  equal compute (2 vs 2A)".
- Paired comparisons across seeds (scenarios share batch order per seed) and bootstrap
  confidence intervals on the test set, not only mean ± std.
- Use the test set once, after all settings are fixed on validation.
- State limitations: one DataDream run, so generator variance isn't measured; the
  scarcity is simulated (FungiTastic has more real images than we use).

## 10. Priorities

| Priority | Work |
|---|---|
| Must | Controls 2A, 3C, 5A, 7A, 8C; calibration; accuracy per species; statistical practice |
| Should | 1×k curve, run S, synthetic subsets, unknown-species detection |
| If time allows | Forgetting benchmarks (cheap if full fine-tuning runs anyway); Indian Food as a contrast dataset |

## 11. Continual learning: new direction (2026-12-14)

**Why.** With the real images available, augmentation of the same size beats DataDream
images in every pairing, mixed or in a helper (`results_archive/run2_vm/final/`). Synthetic images
need a setting where augmentation is impossible: the old training photos are gone. The
question becomes: **when old photos can't be kept, what should be kept instead (a
generator, a few photos, feature statistics, nothing), and should replay be mixed into
training or kept apart in per-stage helpers?** Accuracy, compute and storage together.

**Setting.** The 30 species arrive in two stages, January and June (15 each, random per
split). After January, its photos are gone except what a method keeps. Test on all 30 species
with no stage label (class-incremental). The DataDream LoRA is 19.4 MB; the 480 real photos
are 29.3 MB (~61 KB each), so the generator costs as much storage as ~10 photos per species.

**Hypothesis.** In MTIL (GIFT, LoRA-Loop, MoE-Adapter) the stages are different datasets,
easy to tell apart, and generic images protect most knowledge, so replay-free methods do
well. Within one fine-grained domain the stages look alike: replay-free routers should fail
to pick the right stage, and that is where images of the old species should matter.

**Step 1: frozen CLIP** (`pipelines/continual/frozen.py`, < 30 GPU-minutes; methods listed in its
docstring). One head trained on January, then June plus what was kept: nothing, k real photos
(1, 2, 5, 10), 1 photo + 200 augmented copies, feature statistics, a prototype classifier,
DataDream images as labels (old only, old + new, most confident) or as distillation targets.
Per-stage experts combined by: plain concatenation, an autoencoder router (MoE-Adapter's
DDAS), a feature-statistics router, a router or score calibration trained on DataDream images
of both stages, and the true stage (upper bound). Fixed steps, final weights (January's
validation photos are gone too). Each kept memory counts for half the loss. Caveat: the LoRA
has seen June's photos; a strict version needs a January-only LoRA (~8 GPU-hours).

**Step 2, if step 1 shows a gap: fine-tuned CLIP** (~8 GPU-hours): the same memories, plus
a weight penalty only and distillation on real photos of other FungiTastic species (GIFT
found generic images protect most knowledge), 3 splits × 3 seeds.

**Then:** more stages (5 × 6 species), a January-only LoRA, a memorisation check (nearest
real image of each synthetic one), the storage curve, and CUB-200 with the standard
few-shot class-incremental split to compare with Kim et al. (ICCVW 2025).

**Closest work.** GIFT (CVPR 2025), LoRA-Loop (ICCVW 2025), MoE-Adapter (CVPR 2024): MTIL,
plenty of data, no storage-matched or augmentation controls, no costs. Kim et al., "Can
Synthetic Images Conquer Forgetting?" (ICCVW 2025): adapted generators help on CUB-200
(+5.7 points) with a ResNet-18, but no augmentation control, no storage matching, no
distillation or helpers, no costs. Also check CD-FSCIL (arXiv 2511.18516) and
"Exemplar-Free Few-Shot Class-Incremental Learning with Frozen Statistics" (arXiv 2612.13285).

**Frozen results so far (2026-12-14).** Feature statistics beat the generator at 2 and 5
stages and across settings (`results/continual/overnight_summaries.txt`). An LDA-style
classifier (species means + one shared covariance, shrinkage 0.5, not tuned) reaches 54.4 at
2 and 5 stages, above keeping every old photo (50.6); it is order-invariant, so it never
forgets (`results/continual/routers_summaries.txt`). This is a known baseline (streaming LDA,
FeCAM, RanPAC, First Session Adaptation); the generative-replay papers don't compare with it.

## 12. The real-versus-synthetic gap: fix or isolate (2026-12-14)

Pitch: DREAM-style methods fix the synthetic-real gap; with a strong pretrained backbone and
few real photos, is it better to avoid it, and what can isolation (a separate helper) do that
fixing can't? Part 1 had mixing and the helper tied (2 = 3 = 51.3) and augmentation ahead
(3C 52.2), so isolation's claim can't be accuracy; it has to be a property only it has.
`pipelines/analysis/gap_experiments.py`, cached frozen-CLIP features, CPU:

1. **Gap directions (run first).** Per-species real − synthetic mean; cosine between species,
   leave-one-out cosine with the shared direction, share explained; references: split-half
   reliability of one species' gap and random directions. Shared directions are what a single
   correction (DREAM's centering, the leave-one-species-out idea) needs.
2. **Fix versus isolate.** Part 1's probe (same training function and settings) with the synthetic
   features centred, CORAL-matched or moved per species, against the helper. Predicted: little
   change, since part 1 is symmetric (every species has both). Then the same centring on
   continual replay, where old species have only synthetic images (asymmetric): the shift is
   measured on the new species and applied to the old. Predicted: helps there. Even fixed,
   replay must be compared with LDA (54.4) and statistics (48.5).
3. **Per-species helper weights without validation photos.** The synthetic-only helper never
   saw the real training photos, so its accuracy on them is a per-species trust score
   (shrunk towards the mean). Compared with part 1's one validation-chosen weight; also its
   Spearman correlation with each species' gain from the helper.

Next, only if directions are shared: does the gap stay the same after fine-tuning (scenario 4's
saved encoders against original CLIP; real − augmented as the control)?
