"""Run a pipeline script on a Modal GPU, with the data on the Modal Volume "ss-data".

The volume mirrors what the scripts expect on the GCP VM (uploaded once from its disk):
  /datasets/FungiTastic/...        real photos (the split CSVs give /home/user/datasets/... paths)
  /synthetic/                      data/synthetic (DataDream images, one folder per species)
  /lora/pytorch_lora_weights.safetensors
  /clip/                           CLIP weights (models/clip)
  /augmented/, /checkpoints/       data/augmented and scenario 4's saved models (outputs/checkpoints)
  /results/, /cache/               outputs and feature caches written by runs here

    modal run --detach scripts/modal_app.py --job helper_aug_synth --gpu L4
    modal run --detach scripts/modal_app.py --job background --gpu L4
    modal run --detach scripts/modal_app.py --job continual_finetune --gpu A100
    modal run --detach scripts/modal_app.py --job quality_calibration --gpu L4
    modal run --detach scripts/modal_app.py --job drift --gpu A100
    modal run --detach scripts/modal_app.py --job diversity_calibration --gpu L4
    modal run --detach scripts/modal_app.py --job encoder_probe --gpu L4
    modal volume get ss-data results/continual_ft results_archive/modal/

The container has no .git, so the commit of the code it was given is written into each run's
*_info.json afterwards (git_commit), with ran_on = "modal".
"""
import json
import subprocess
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent  # the repo root (this file is in scripts/)
COMMIT = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
DIRTY = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "pipelines"],
                            cwd=ROOT, capture_output=True, text=True).stdout.strip())

vol = modal.Volume.from_name("ss-data", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install("torch==2.15.0", "torchvision==0.29.2", "pandas", "numpy", "scipy", "scikit-learn",
                 "ftfy", "regex", "tqdm", "transformers==5.27.1", "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6")
    .add_local_dir(ROOT / "pipelines", "/root/ss/pipelines", ignore=["__pycache__"])
    .add_local_dir(ROOT / "data" / "splits", "/root/ss/data/splits")
    .add_local_dir(ROOT / "results_archive/run2_vm" / "final", "/root/ss/results_final")  # run files of the final runs
)
app = modal.App("synthetic-sidekick", image=image)

FINAL = ["--results", "results_final"]
# The final run's settings (scripts/next_runs.sh "final", results_archive/run2_vm/lr_choice.txt)
FINAL_SETTINGS = ["--seeds", *"01234", "--finetune-seeds", *"0123456789",
                  "--linear-lr", "3e-2", "--linear-steps", "1600", "--helper-lr", "1e-2", "--helper-steps", "1050",
                  "--ft-lr", "2e-5", "--ft-steps", "850"]
JOBS = {  # job -> steps of (module, output folder under results/, arguments); a failed step doesn't stop the next
    "background": [  # real vs synthetic gap with the mushroom or its background masked out (CLIPSeg)
        ("pipelines.analysis.background_test", "background",
         FINAL + ["--out", "results/background", "--train-device", "cuda", "--num-workers", "8"])],
    "helper_aug_synth": [  # 3CS and 8CS; 8CS loads scenario 4's fine-tuned models from /checkpoints
        ("pipelines.run_all", "final_cs",
         ["--scenarios", "3CS", "8CS", *FINAL_SETTINGS, "--out-dir", "results/final_cs"])],
    "continual_finetune": [
        ("pipelines.continual.finetune", "continual_ft", ["--lora", "/vol/lora/pytorch_lora_weights.safetensors"])],
    "quality_calibration": [
        ("pipelines.analysis.synthetic_quality", "run4/quality", FINAL + ["--out", "results/run4/quality"]),
        ("pipelines.analysis.calibration_controls", "run4/calib_linear",
         FINAL + ["--settings", "linear", "--out", "results/run4/calib_linear"]),
        ("pipelines.analysis.calibration_controls", "run4/calib_finetune",
         FINAL + ["--settings", "finetune", "--out", "results/run4/calib_finetune"])],
    "drift": [
        ("pipelines.continual.drift", "drift", ["--lora", "/vol/lora/pytorch_lora_weights.safetensors"])],
    "encoder_probe": [  # mixing vs helper: is 5A's gain in the encoder? Retrains 5A, loads 4 from /checkpoints
        ("pipelines.analysis.encoder_probe", "encoder_probe", FINAL + ["--out", "results/encoder_probe"])],
    "diversity_calibration": [
        ("pipelines.analysis.synthetic_diversity", "diversity", FINAL + ["--out", "results/diversity", "--train-device", "cuda"]),
        ("pipelines.analysis.calibration_controls", "run5/calib_linear",
         FINAL + ["--settings", "linear", "--out", "results/run5/calib_linear"]),
        ("pipelines.analysis.calibration_controls", "run5/calib_finetune",
         FINAL + ["--settings", "finetune", "--out", "results/run5/calib_finetune"])],
}


def _link(target, link):
    link = Path(link)
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.exists():
        link.symlink_to(target)


@app.function(volumes={"/vol": vol}, timeout=24 * 3600, cpu=8, memory=32768, gpu="A100")
def run(job: str, args: list, commit: str, dirty: bool):
    Path("/root/ss/DataDream").mkdir(exist_ok=True)  # tracking.py runs git there; the submodule isn't shipped
    _link("/vol/datasets", "/home/user/datasets")
    _link("/vol/synthetic", "/root/ss/data/synthetic")
    _link("/vol/augmented", "/root/ss/data/augmented")
    _link("/vol/clip", "/root/ss/models/clip")
    _link("/vol/checkpoints", "/root/ss/outputs/checkpoints")
    for d in ("results", "cache/quality", "cache/continual", "cache/drift", "cache/background"):
        Path("/vol", d).mkdir(parents=True, exist_ok=True)
    _link("/vol/cache/quality", "/root/ss/outputs/quality")
    _link("/vol/cache/continual", "/root/ss/outputs/continual")
    _link("/vol/cache/background", "/root/ss/outputs/background")
    _link("/vol/cache/drift", "/root/ss/outputs/drift")  # continual/drift.py's saved encoders
    _link("/vol/results", "/root/ss/results")

    done = threading.Event()
    def commit_often():  # finished runs are appended to a CSV as they go; keep them if the job dies
        while not done.wait(600):
            vol.commit()
    threading.Thread(target=commit_often, daemon=True).start()

    codes = []
    for module, out_name, step_args in JOBS[job]:
        cmd = ["python", "-m", module, *step_args, *args]
        print(f"[{time.strftime('%H:%M:%S')}] running:", " ".join(cmd), flush=True)
        codes.append(subprocess.run(cmd, cwd="/root/ss").returncode)
        print(f"[{time.strftime('%H:%M:%S')}] exit code {codes[-1]}", flush=True)
        out = Path("/root/ss/results", out_name)
        for info in [*out.glob("*_info.json"), *out.glob("*_seed*.json")]:  # run_all writes <scenario>_seed<N>.json
            d = json.loads(info.read_text())
            d.update(git_commit=commit, git_uncommitted_changes=dirty, ran_on="modal")
            info.write_text(json.dumps(d, indent=2, default=str) + "\n")
        vol.commit()
    done.set()
    return codes


@app.function(volumes={"/vol": vol}, gpu="T4", timeout=600)
def check():
    """Builds the image and checks the code imports, the GPU is seen and what the volume holds."""
    import os
    import torch
    import sys; os.chdir("/root/ss"); sys.path.insert(0, "/root/ss")
    import pipelines.continual.finetune  # noqa: F401
    top = {p.name: sum(1 for _ in p.rglob("*") if _.is_file()) for p in Path("/vol").iterdir() if p.is_dir()}
    return f"torch {torch.__version__}, cuda {torch.cuda.is_available()}, volume files {top}"


@app.local_entrypoint()
def main(job: str = "continual_finetune", gpu: str = "A100", args: str = ""):
    f = run.with_options(gpu=gpu)
    print(f"{job} on {gpu}, code at {COMMIT}{' (uncommitted changes in pipelines/)' if DIRTY else ''}")
    print("exit codes", f.remote(job, args.split(), COMMIT, DIRTY))
