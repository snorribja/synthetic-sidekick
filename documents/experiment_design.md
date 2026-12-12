# Experiment design: decisions and rationale

This note records what we decided about the experiment design and why. The 8 original
scenarios and the data pipeline are already implemented (see `CLAUDE.md` and
`pipelines/README.md`). The controls and extra evaluations in sections 5–7 are
**planned, not yet implemented**.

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
- **DataDream trains on exactly these 480 images** (`datadream.sh` passes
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

Built: 0, 3R, 8R, S, 2B, 3B, 1K, 4K (see `pipelines/README.md`). Still planned: 2A, 5A, 7A,
3C, 8C.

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

**R: helper trained on the same real data (built).** The simplest version of the C
question: same structure as 3 and 8, but the helper sees only the real training images.
C (augmented real) is the stronger version of the same control.

| # | Same as | Question |
|---|---|---|
| 3R | 3 | Does a synthetic helper beat a helper on the real data we already have? |
| 8R | 8 | Same, with full fine-tuning |

**0: zero-shot CLIP alone (built).** No training and no helper: the floor for every
scenario, and the base that 6 and 7 add a helper to.

**B: plain Stable Diffusion 2.1 (no DataDream adaptation), same prompt, 200 per species (built:
`bash datadream.sh generate-plain`, then scenarios 2B and 3B).**

| # | Same as | Question |
|---|---|---|
| 2B | 2 | Is DataDream's adaptation worth its cost when mixing? |
| 3B | 3 | Same, for the helper |

Final-layer scenarios only, to keep cost down. Needs one extra generation run, no
DataDream training.

**Implementation note.** Final-layer scenarios train on cached CLIP features, so
augmentation can't be applied during training. We precompute about 12 augmented copies
of each real image (~192 per species, close to the 200 synthetic), cache their
features once and use them as the "synthetic" pool. Planned option in `runner.py`:
`--aux-source {datadream,plain_sd,augmented}`.

## 6. Analysis runs (planned)

| Run | Setup | Why |
|---|---|---|
| S (built) | final layer trained on synthetic only, tested on real | Measures how much real-world information the synthetic images contain. This is an analysis run; the baseline is still scenario 1. |
| 1×k (built: `extend_real.py` + scenario 1K; 4K for full fine-tuning) | scenario 1 with 24, 32 and 48 real images per species | Accuracy vs real images, so results can be stated as "200 synthetic images ≈ X real images" |
| 2/3 × n | scenarios 2 and 3 with 50 and 100 synthetic images per species (subsets of the same set) | Whether more synthetic images keep helping. No new generation needed. |

## 7. Evaluation beyond accuracy (planned)

Already measured: test accuracy, macro F1, training time, peak GPU memory, inference
latency. Added:

1. **Calibration:** expected calibration error (ECE) and negative log-likelihood.
   Scenarios 3 and 6–8 mix probabilities from two models, so how trustworthy the
   probabilities are matters.
2. **Accuracy for each species**, grouped by how common the species is in the test set
   and by CLIP's zero-shot accuracy on it. Shows where synthetic data helps.
3. **Unknown-species detection:** AUROC for telling our 30 species from 2023 images of
   species we didn't choose, using maximum softmax probability. A fixed sample (e.g.
   2,000 images) goes in `data/splits/ood.csv`.
4. **Forgetting (scenarios 4, 5, 8 only):** zero-shot accuracy of the fine-tuned image
   encoder with the original text encoder on Flowers102 and DTD, compared with original
   CLIP. Frozen-backbone scenarios can't forget. New question: does mixing synthetic
   data make forgetting worse or better?

## 8. Comparisons in the paper

1. **Does synthetic data help?** 1 vs 2 and 3; 4 vs 5 and 8; 6 vs 7.
2. **Is it more than augmentation?** 2 vs 2A, 5 vs 5A, 7 vs 7A.
3. **Mixing or a separate helper?** 2 vs 3 and 5 vs 8, read together with 3C and 8C so
   the helper gets credit only for what combining two models wouldn't give anyway.
4. **Is DataDream needed?** 2 vs 2B, 3 vs 3B.
5. **What is a synthetic image worth?** The 1×k curve, plus the compute cost of each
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
| If time allows | 2B, 3B; forgetting benchmarks (cheap if full fine-tuning runs anyway); Indian Food as a contrast dataset |
