# Results archive

Committed copies of finished runs. Scripts write to `results/`, which is git-ignored; once a run
is done its output is copied here, so the numbers are kept and every analysis reads from one place.
Each run's JSON or `*_info.json` records the commit, data fingerprints and settings it was made with.
Paths written inside those files are as they were at the time (`results/...`, older module names).

| Folder | Where it ran | What it holds | Made by |
|---|---|---|---|
| `run1_vm/` | GCP VM, 2026-12-12 | First full run: 15 scenarios, learning-rate pilots | `scripts/after_generation.sh` |
| `run2_vm/` | GCP VM, 2026-12-13 | Second run: every scenario, 5 seeds (10 for fine-tuning), loss-weight and synthetic-count sweeps, 1K (`extrareal_*`). **The main results.** | `scripts/next_runs.sh` |
| `modal/final_cs/` | Modal | Helper on augmented + synthetic (`*__helper_aug_synth`) with the final settings | `scripts/modal_app.py --job helper_aug_synth` |
| `modal/background/` | Modal | Is the real-vs-synthetic gap in the background or the mushroom? | `pipelines.analysis.background_test` |
| `modal/run4/`, `modal/run5/` | Modal | Synthetic-set quality; calibration controls (linear and fine-tuned) | `pipelines.analysis.synthetic_quality`, `.calibration_controls` |
| `modal/diversity/` | Modal | Augmented DataDream images: is diversity what they lack? | `pipelines.analysis.synthetic_diversity` |
| `modal/drift/` | Modal | Continual test, fine-tuned CLIP: correcting stale statistics | `pipelines.continual.drift` |
| `modal/continual_ft/` | Modal | Continual test step 2: CLIP fine-tuned at every stage, or at stage 1 then frozen | `pipelines.continual.finetune` |
| `cpu/continual/` | local CPU | Continual test step 1 (frozen CLIP) and better routers, 2 and 5 stages | `pipelines.continual.frozen`, `.routers` |
| `cpu/gap/` | local CPU | Real-vs-synthetic gap: shared direction, centring, per-species helper trust | `pipelines.analysis.gap_experiments` |
| `cpu/centring/` | local CPU | Synthetic-only models after removing the gap | `pipelines.analysis.centring_probe` |
| `cpu/lda/` | local CPU | LDA on part 1's few-shot split | `pipelines.analysis.lda_baselines` |
| `cpu/errors/` | local CPU | Which test photos each kind of extra data fixes | `pipelines.analysis.error_analysis` |
| `cpu/temporal/` | local CPU | Seen vs unseen months | `pipelines.analysis.temporal_analysis` |
| `cpu/similarity/` | local CPU | Species similarity and separability | `documents/scripts/make_similarity_figures.py` |

`run3_vm/` (GCP VM, 2026-12-16) holds the per-species-seed check (`pipelines.analysis.seed_check`);
see its README.

The home folder in the image paths of `data/splits*/*.csv`, `data/augmented/manifest.csv`,
`data/synthetic/cost.json` and the logs was renamed to `/home/user` after the runs, so the
`splits_md5` and the augmented set's `synthetic_md5`/`augmented_md5` recorded in run files no longer
match the committed files. Nothing else differs: with `/home/user` replaced by the original home
folder (`/home/Avani`), the split files give the recorded `bc193a2e…` (and `train.csv` the
`c8048b9a…` in both `generation.json` files) and the augmented manifest gives `3c7ea536…`.
`data/synthetic/manifest.csv` has no such paths and matches its recorded `7984a8f8…` as committed.

To bring back a Modal run: `modal volume get ss-data results/<name> results_archive/modal/`.
