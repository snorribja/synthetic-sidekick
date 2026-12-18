# Running the data pipeline on the GPU VM

This file takes you from an empty VM to the FungiTastic-Mini splits, the DataDream synthetic
images, and the experiment results. Run every step on the GCP VM `synthetic-sidekick-gpu`,
in order. The background (why 30 species, 16 shots and so on) is in `documents/experiment_design.md`, and
`pipelines/README.md` explains the scenarios.

Three points are marked **Send back**: check the output there before going on. Those are the
places where the code makes assumptions about the data.

---

## 0. Connect to the VM

```bash
gcloud compute ssh synthetic-sidekick-gpu \
  --project=synthetic-sidekick --zone=northamerica-northeast2-b --tunnel-through-iap
```

If this fails with `4033 'not authorized'`, the project owner has to give your Google account
the IAP and Compute roles:

```bash
for role in roles/iap.tunnelResourceAccessor roles/compute.osAdminLogin \
            roles/compute.instanceAdmin.v1 roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding synthetic-sidekick --member=user:<email> --role=$role
done
```

**Run anything long inside `tmux`**, so it keeps running if SSH drops:
`tmux new -s work` starts a session, `Ctrl-b d` leaves it running, and `tmux attach -t work` reconnects.

Before starting, check the GPU and the free disk space:

```bash
nvidia-smi        # should show one NVIDIA L4 (24 GB)
df -h ~           # needs room for the dataset (a few GB), SD 2.1 weights (~5 GB) and outputs
```

## 1. Get the code and a Python environment

```bash
cd ~
git clone https://github.com/snorribja/synthetic-sidekick.git
cd synthetic-sidekick
git checkout main
git submodule update --init          # the DataDream code (pinned commit)

python3 -m venv ~/ss-env
source ~/ss-env/bin/activate         # do this again in every new shell or tmux window
pip install --upgrade pip
pip install -r requirements.txt      # PyTorch, OpenAI CLIP, pandas, scikit-learn
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must print True
```

If `cuda.is_available()` is `False`, install the PyTorch build for the VM's CUDA version
(see pytorch.org, "Get started") and check again.

## 2. Download FungiTastic-Mini

Use the dataset authors' download script. It needs no account and fetches only the Mini
subset at one image size. Keep the dataset **outside** the repo so it can't be committed by
accident.

```bash
sudo apt-get install -y wget         # the script downloads with wget
mkdir -p ~/datasets                  # --save_path must already exist
git clone https://github.com/bohemianvra/FungiTastic.git ~/FungiTastic-code
cd ~/FungiTastic-code/dataset
python download.py --metadata --images --subset m --size 500 --save_path ~/datasets
cd ~/synthetic-sidekick
```

- `--subset m` is Mini: train, val, test and DNA-test, about 70k images.
- `--size 500` gives 500 px images. Other options are `300`, `720` and `fullsize`.
  We use 500 because DataDream trains Stable Diffusion at 512 px; CLIP only needs 224 px.
- The files land in `~/datasets/FungiTastic/`, with the metadata CSVs under
  `~/datasets/FungiTastic/metadata/`. The zip files are deleted after unpacking.
- If the script's server is down, the full dataset is also on Kaggle (`picekl/fungitastic`).
  That needs a Kaggle account and API token, and it is about 50 GB at 500 px.

### Check the metadata — **Send back**

The column names were checked against the metadata on 2026-12-11: `species`, `observationID`,
`year` and `filename` are all there, and filenames such as `0-4100092094.JPG` are unique
across the splits. Still run this, mainly to see where the images were unpacked:

```bash
find ~/datasets/FungiTastic/metadata -name '*.csv' | sort
python - <<'EOF'
import glob, os, pandas as pd
for f in sorted(glob.glob(os.path.expanduser('~/datasets/FungiTastic/metadata/**/*Mini*.csv'), recursive=True)):
    df = pd.read_csv(f, low_memory=False)
    print(f, len(df), 'rows')
    print(list(df.columns))
    print(df.iloc[0].to_dict(), '\n')
EOF
ls ~/datasets/FungiTastic
ls ~/datasets/FungiTastic/* | head -20
```

The last two commands show where the images were unpacked. `--image-root` in step 3 takes
every folder that directly contains image files (probably one per split). The train-split
folder isn't needed, because only 2022 and 2023 photos are used.

## 3. Build the splits

Pass the Mini train, val and test CSVs. Leave out `FungiTastic-Mini-DNA-Test.csv`: it mixes
years, including 2022. The script keeps 2022 photos for train/val and 2023 photos for test,
chooses 30 species at random among those with enough images, and takes 16 training images
per species from different observations.

```bash
M=~/datasets/FungiTastic/metadata/FungiTastic-Mini
python -m pipelines.data.prepare_splits \
  --metadata $M/FungiTastic-Mini-Train.csv $M/FungiTastic-Mini-Val.csv $M/FungiTastic-Mini-Test.csv \
  --image-root <folder with the val (2022) images> <folder with the test (2023) images> \
  --max-classes 30 --shots 16 --max-val-per-class 20 --seed 0
```

This writes `data/splits/` (CSV files, `classes.csv` and `prompt.txt`) and links the 16 × 30
training images into `data/real/seed0/<species>/` for DataDream.

**Send back** what it prints. A dry run on the real metadata (with stand-in files instead of
images) gave:

```
48 classes have enough images for train, val and test
train: 480 images, 480 groups, 30 classes
val: 600 images, 304 groups, 30 classes
test: 4940 images, 2664 groups, 30 classes
```

If it prints `Skipping N images that are missing on disk` with a large N, `--image-root` is
pointing at the wrong folders.

Then commit the splits (CSV files only, they are small):

```bash
git add data/splits && git commit -m "Add FungiTastic-Mini splits (30 species, 16 shots, seed 0)" && git push
```

## 4. Synthetic images with DataDream

From the repo root, inside `tmux`:

```bash
bash scripts/datadream.sh install      # DataDream's Python packages
bash scripts/datadream.sh download     # CLIP ViT-B/16 and Stable Diffusion 2.1 weights into models/
bash scripts/datadream.sh setup        # registers our 30 species inside the DataDream code
bash scripts/datadream.sh train        # one LoRA for the whole dataset, 200 epochs (several hours)
bash scripts/datadream.sh generate     # 200 images per species (several hours)
bash scripts/datadream.sh collect      # copies them to data/synthetic/ + manifest.csv, generation.json
bash scripts/datadream.sh cost         # counts the FLOPs of train and generate -> data/synthetic/cost.json
```

Notes:

- `train` and `generate` record their own wall time, GPU and peak GPU memory in
  `outputs/costs/`. `cost` adds FLOPs (it loads Stable Diffusion and counts one training
  step and one image; a few minutes) and writes `cost.json` next to the images. This is the
  one-off synthetic cost in our compute comparison. **Commit `data/synthetic/cost.json`**
  with the manifest.
- **If `train` runs out of GPU memory** (`CUDA out of memory`), open `scripts/datadream.sh`, add
  `--mixed_precision=fp16` to the `accelerate launch` line under `train)`, and run `train`
  again.
- **If `train` or `generate` fails on import or with an API error** from `diffusers`,
  `peft` or `transformers`: DataDream's code is from 2024 and these packages are not pinned.
  Check the error against the output of `pip list | grep -iE "diffusers|peft|transformers|accelerate"`.
  The fix is usually to install older versions.
- `setup` edits files inside `DataDream/`. Never commit those edits.
  (`git -C DataDream checkout -- .` undoes them.)

### Look at the images — **Send back**

Before running any experiments, check that the synthetic images look like the real species:

```bash
python - <<'EOF'
import random
from pathlib import Path
from PIL import Image
random.seed(0)
species = sorted(p.name for p in Path('data/synthetic').iterdir() if p.is_dir())[:6]
tile, rows = 160, []
for s in species:
    real = sorted(Path('data/real/seed0', s).iterdir())[:4]
    synth = random.sample(sorted(Path('data/synthetic', s).glob('*.png')), 4)
    rows.append([Image.open(p).convert('RGB').resize((tile, tile)) for p in real + synth])
grid = Image.new('RGB', (8 * tile, len(rows) * tile), 'white')
for r, row in enumerate(rows):
    for c, im in enumerate(row):
        grid.paste(im, (c * tile, r * tile))
grid.save('real_vs_synthetic.jpg')
print('Each row is one species: 4 real images, then 4 synthetic ones.', species)
EOF
```

Copy the grid to your laptop (run this **on your laptop**, not on the VM) and look at it:

```bash
gcloud compute scp synthetic-sidekick-gpu:~/synthetic-sidekick/real_vs_synthetic.jpg . \
  --project=synthetic-sidekick --zone=northamerica-northeast2-b --tunnel-through-iap
```

Then commit the synthetic-set record. The images themselves are git-ignored and stay on the VM.

```bash
git add data/synthetic/manifest.csv data/synthetic/generation.json
git commit -m "Add synthetic set record (DataDream, 200 per species)" && git push
```

### Extra data for the controls

Controls 2A, 5A, 7A, 3C and 8C need augmented copies of the real training images, and 1K
needs more real training images. Inside `tmux`, after `setup`:

```bash
python -m pipelines.data.make_augmented   # 200 per species from the 16 real ones; a few minutes, no GPU needed
python -m pipelines.data.extend_real --shots 64 --out data/splits_real64 \
    --metadata <the same CSVs as step 3> --image-root <the same folders as step 3>
git add data/augmented/manifest.csv data/augmented/generation.json data/augmented/cost.json \
    data/synthetic/cost.json data/splits_real64
git commit -m "Add augmented set record and 64-shot splits" && git push
```

`extend_real` prints a warning if some species have fewer than 64 usable training images;
send that line back.

## 5. Pilot: choose the training lengths

```bash
python -m pipelines.run_all --pilot --linear-steps 2000 --helper-steps 2000 --ft-steps 1000
```

This prints suggested values for `--linear-steps`, `--helper-steps` and `--ft-steps` and
writes `results/pilot/pilot_curves.csv`. If it says a curve was still improving at the end,
rerun with a larger budget. To compare learning rates, run the pilot once per value, each
with its own `--out-dir`, e.g.:

```bash
python -m pipelines.run_all --pilot --linear-lr 1e-2 --out-dir results/pilot_lr1e-2
```

Keep one learning rate per model type: the best one on validation.

## 6. Full runs

Commit and push any code changes first, so every result points at an exact commit. Then:

```bash
python -m pipelines.run_all --linear-steps <N> --helper-steps <N> --ft-steps <N>
```

By default this runs all 19 scenarios and controls: seeds 0–4 for the cheap ones, and seeds
0–2 for full fine-tuning (4, 5, 8, 5A, 8C, 5AS). Scenario 4's fine-tuned model is saved in
`outputs/checkpoints/` (about 350 MB per run) and reused by 8 and 8C, so only 4, 5, 5A and 5AS
actually fine-tune. Delete `outputs/checkpoints/` when all runs are done. Controls whose
extra data doesn't exist yet (2A, 5A, 7A, 3C, 8C, 2AS, 3AS, 5AS, 1K) are skipped with a message. The results go to `results/`: one JSON per run, plus
`summary.csv`, `summary_mean_std.csv` and `costs.csv` (FLOPs and time per scenario, with the
one-off cost of its images). Copy them to your laptop with `gcloud compute scp
--recurse` (as above), or upload them wherever the team keeps results. `results/` is
git-ignored.

**When you're done, stop the VM.** It costs money while it runs:

```bash
gcloud compute instances stop synthetic-sidekick-gpu --project=synthetic-sidekick --zone=northamerica-northeast2-b
```
