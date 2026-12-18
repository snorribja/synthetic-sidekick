# Results of the second run (2026-12-13)

Copied from `results/` on the GPU VM after `STOP_VM=1 bash next_runs.sh` (code at `ded25ec`).
`results/` itself is git-ignored; this copy is committed so the numbers are kept.

- `final/`: every scenario except 1K, 5 seeds (10 for full fine-tuning), with the learning
  rates chosen below. Includes 2AS, 3AS and 5AS. As in `results_archive/run1_vm/`, one JSON per run (now
  also with calibration (ECE, NLL), per-species accuracy and the test predictions),
  `summary.csv`, `summary_mean_std.csv` and `costs.csv`, plus:
  - `per_species.csv`: test accuracy per species and scenario, mean over seeds.
  - `domain_gap.csv`: proxy A-distance between the real images and the synthetic or augmented
    ones, overall and per species, joined with each species' gain per scenario pair.
  - `domain_gap_correlation.csv`: Spearman correlation between the distance and the gain.
- `loss_weight_{0.1,0.25,0.75}/`: scenarios 2 and 7 with that share of the loss on the
  synthetic images (0.5, the default, is in `final/`).
- `synth_per_class_{50,100}/`: scenarios 2, 3, 7 and S with the first 50 or 100 synthetic
  images per species (200 is in `final/`).
- `pilot2_lr_{3e-2,1e-1,3e-1}/pilot/`: the seed-0 learning-rate pilots; `lr_choice.txt`, the
  rates chosen from them and from the first run's 1e-2 pilot.
- `next_runs.log`: the full log, including the first attempt, which ran on the CPU (the GPU
  driver was not built for the new kernel), and the second, which crashed when the disk
  filled up. Finished runs were kept and read back on the third attempt.

Settings: final layer lr 3e-2 for 1,600 steps (was 1e-2 for 1,800); helper lr 1e-2 for 1,050
steps; full fine-tuning lr 2e-5 for 850 steps. 1K (`extrareal`) did not run: the metadata path
in `next_runs.sh` was wrong, fixed in `97df9cf`.

Summary and findings: `pipelines/README.md` ("Results") and `documents/explainers/results_explainer.html`.
