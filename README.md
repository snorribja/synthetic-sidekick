# Synthetic Sidekick

Is synthetic training data more useful **mixed into fine-tuning** or **isolated in a helper model**,
in accuracy and compute, compared with fine-tuning on real data alone? CLIP ViT-B/16 on
fine-grained fungi (FungiTastic), with synthetic images from Stable Diffusion 2.1 adapted by
DataDream. A second part asks what to keep when old photos are gone (continual learning).

Start with `documents/experiment_design.md` (what and why) and the explainers in
`documents/explainers/` (open the HTML files in a browser).

## Layout

```
pipelines/                 all experiment code; run from the repo root as python -m pipelines.<...>
  run_all.py               run scenarios over seeds, write results/summary.csv (or --pilot)
  runner.py, common.py     one scenario's flow; shared data, models, training, evaluation
  tracking.py, flops.py    provenance of each result; FLOP counting
  costs.py                 results/costs.csv: each scenario's cost plus its data's one-off cost
  scenarios/               one file per scenario, named <main>_<data>[__helper_<data>]
  data/                    build the inputs: splits, DataDream setup, synthetic and augmented sets
  analysis/                follow-up analyses of part 1 (domain gap, quality, calibration, ...)
  continual/               part 2: continual learning (frozen, finetune, routers, drift)
  README.md                steps, scenario tables, results and next experiments
scripts/                   launchers for remote machines
  datadream.sh             install, download, train and generate with DataDream (GCP VM)
  next_runs.sh             the follow-up runs on the GCP VM
  after_generation.sh      first run on the GCP VM, after generation (historical)
  modal_app.py             run a pipeline on a Modal GPU
data/                      splits (committed) and image sets (git-ignored, manifests committed)
results_archive/           committed copies of finished runs; see its README
documents/
  experiment_design.md     design decisions, scenario list, new directions
  experiments_summary.md   what each follow-up experiment found
  vm_guide.md              from an empty GCP VM to results
  explainers/              HTML explainers (pipeline, data, results, continual, research map)
  figures/                 paper figures and images
  tables/                  seed-comparison and calibration tables (.md, .tex, .csv)
  scripts/                 the scripts that make figures/ and tables/
  NNDL_Project_Proposal.pdf
DataDream/                 git submodule (ExplainableML/DataDream at a71515f)
```

Git-ignored and local only: `results/` (live output), `outputs/` (caches, saved models),
`models/` (CLIP, Stable Diffusion), `ss-env/` (Python environment).

## Quick start

```bash
python -m venv ss-env && source ss-env/bin/activate && pip install -r requirements.txt
python -m pipelines.data.prepare_splits --help
python -m pipelines.run_all --scenarios 1 2 3      # needs data/splits and data/synthetic
```

Heavy work (DataDream, full fine-tuning) runs on the GCP VM or Modal: see `documents/vm_guide.md`
and `scripts/modal_app.py`.
