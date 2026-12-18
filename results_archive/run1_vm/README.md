# Results of the first full run (2026-12-12)

Copied from `results/` on the GPU VM after `FULL_RUNS=1 bash after_generation.sh`.
`results/` itself is git-ignored; this copy is committed so the numbers are kept.

- `<scenario>_seed<N>.json`: one file per run. Each holds the settings, the validation curves,
  test accuracy and macro F1, time, FLOPs and memory per phase, and the commit and data
  fingerprints it was made from.
- `summary.csv`: one row per run (65 runs: 15 scenarios × 5 seeds, 3 for full fine-tuning).
- `summary_mean_std.csv`: mean and standard deviation per scenario.
- `costs.csv`: each scenario's own training and inference cost, plus the one-off cost of the
  image set it uses.
- `pilot_lr_{low,mid,high}/pilot/`: the seed-0 pilots for the three learning-rate settings
  (`pilot_curves.csv`, `pilot_suggestion.json`, one JSON per scenario). The `high` setting
  won for every model type.

Settings used: final layer lr 1e-2 for 1,800 steps; helper lr 1e-2 for 1,050 steps; full
fine-tuning lr 2e-5 for 850 steps. Batches of 32 real images, plus 32 synthetic or augmented
images when the model uses them. 1K (`linear_extrareal`) was not run.

Summary, findings, caveats and the next experiments: `pipelines/README.md` ("Results" and
"Next experiments"), and the Results tab of `documents/explainers/pipeline_explainer.html`.
