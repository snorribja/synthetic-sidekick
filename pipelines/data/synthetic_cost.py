"""The one-off compute cost of the synthetic image sets: DataDream training and image generation.

Run on the GPU machine, after `bash scripts/datadream.sh train` and `generate`
(those steps save their wall time, GPU and peak GPU memory in outputs/costs/):

    python -m pipelines.data.synthetic_cost

FLOPs are counted the same way as for the classifiers (pipelines/flops.py): the
Stable Diffusion 2.1 parts are built as DataDream builds them (the same LoRA on
the U-Net and text encoder), one training step and one generated image are
counted, and the totals are those times the number of training samples and
images. Each step costs the same whatever the image, so this is exact.

- Training sample: VAE encoding, text encoder and U-Net forward, backward through
  both into the LoRA weights, at --resolution (DataDream's default, 512).
- Generated image: text encoder (prompt and empty prompt), --inference-steps U-Net
  passes on a batch of 2 (classifier-free guidance), VAE decoding, at the
  pipeline's default size (768 for SD 2.1).

Writes cost.json next to manifest.csv in --synthetic-dir, which pipelines/costs.py
reads to add each scenario's share. Commit it.

If a step ran without scripts/datadream.sh's timing (no outputs/costs/<step>.json), give its
wall time by hand; --times-only adds it to an existing cost.json without loading
Stable Diffusion or recounting FLOPs:

    python -m pipelines.data.synthetic_cost --times-only --seconds train=13633 \
        --seconds-from-images generate=outputs/generated/.../train

--seconds-from-images takes the time between the first and the last image written to
that folder (it misses the time to the first image, a few seconds). Times given this
way are marked "seconds_source" in cost.json.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from pipelines import flops, tracking

ROOT = Path(__file__).resolve().parents[2]
UNET_LORA_TARGETS = ["to_k", "to_q", "to_v", "to_out.0", "add_k_proj", "add_v_proj"]  # as in datadream.py
TEXT_LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sd", type=Path, default=ROOT / "models/sd2.1", help="Stable Diffusion 2.1 weights")
    p.add_argument("--splits", type=Path, default=ROOT / "data/splits",
                   help="DataDream trains on exactly train.csv's images")
    p.add_argument("--synthetic-dir", type=Path, default=ROOT / "data/synthetic")
    p.add_argument("--timings", type=Path, default=ROOT / "outputs/costs", help="Written by scripts/datadream.sh")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--resolution", type=int, default=512, help="DataDream's training resolution (its default)")
    p.add_argument("--rank", type=int, default=16, help="LoRA rank (DataDream's default)")
    p.add_argument("--images-per-class", type=int, default=200)
    p.add_argument("--inference-steps", type=int, default=50)
    p.add_argument("--guidance-scale", type=float, default=2.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seconds", nargs="+", default=[], metavar="STEP=SECONDS",
                   help="Wall time of a step (train, generate) that has no timing file")
    p.add_argument("--seconds-from-images", nargs="+", default=[], metavar="STEP=FOLDER",
                   help="Wall time of a step from the first and last image file it wrote")
    p.add_argument("--times-only", action="store_true",
                   help="Only add the times to an existing cost.json; don't recount FLOPs")
    return p.parse_args(argv)


PART_OF_STEP = {"train": "datadream_training", "generate": "generation"}


def manual_seconds(args):
    """{step: (seconds, source)} from --seconds and --seconds-from-images."""
    out = {}
    for spec in args.seconds:
        step, value = spec.split("=", 1)
        out[step] = (float(value), "given by hand (--seconds)")
    for spec in args.seconds_from_images:
        step, folder = spec.split("=", 1)
        times = [p.stat().st_mtime for p in Path(folder).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        if not times:
            raise SystemExit(f"No images in {folder}")
        out[step] = (max(times) - min(times), f"first to last image file in {folder}")
    unknown = set(out) - set(PART_OF_STEP)
    if unknown:
        raise SystemExit(f"Unknown steps {sorted(unknown)}; use {sorted(PART_OF_STEP)}")
    return out


def add_times(cost, manual):
    """Fill in hand-given times and the total. The total is None while any part has no time."""
    for step, (seconds, source) in manual.items():
        part = cost["parts"].get(PART_OF_STEP[step])
        if part is not None and "seconds" not in part:
            part.update({"seconds": seconds, "seconds_source": source})
            part.pop("note", None)
    times = [part.get("seconds") for part in cost["parts"].values()]
    cost["gpu_seconds_total"] = None if None in times else sum(times)
    return cost


def load_parts(sd_dir, device):
    from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    parts = {
        "vae": AutoencoderKL.from_pretrained(sd_dir, subfolder="vae"),
        "text_encoder": CLIPTextModel.from_pretrained(sd_dir, subfolder="text_encoder"),
        "unet": UNet2DConditionModel.from_pretrained(sd_dir, subfolder="unet"),
    }
    for model in parts.values():
        model.to(device).requires_grad_(False).eval()
    parts["tokenizer"] = CLIPTokenizer.from_pretrained(sd_dir, subfolder="tokenizer")
    parts["noise_scheduler"] = DDPMScheduler.from_pretrained(sd_dir, subfolder="scheduler")
    pipe = StableDiffusionPipeline.from_pretrained(sd_dir, vae=parts["vae"], text_encoder=parts["text_encoder"],
                                                   unet=parts["unet"], tokenizer=parts["tokenizer"],
                                                   safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return parts, pipe.to(device)


def add_lora(parts, rank):
    from peft import LoraConfig

    for model, targets in ((parts["unet"], UNET_LORA_TARGETS), (parts["text_encoder"], TEXT_LORA_TARGETS)):
        model.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian", target_modules=targets))


def training_sample_flops(parts, prompt, resolution, device):
    """FLOPs of one DataDream training sample (one image of a batch), forward and backward."""
    vae, text_encoder, unet, scheduler = parts["vae"], parts["text_encoder"], parts["unet"], parts["noise_scheduler"]
    ids = parts["tokenizer"]([prompt], padding="max_length", max_length=parts["tokenizer"].model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(device)
    pixels = torch.randn(1, 3, resolution, resolution, device=device)
    unet.train()
    text_encoder.train()

    def step():
        with torch.no_grad():
            latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
        noise = torch.randn_like(latents)
        t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device)
        hidden = text_encoder(ids)[0]
        pred = unet(scheduler.add_noise(latents, noise, t), t, hidden, return_dict=False)[0]
        F.mse_loss(pred.float(), noise.float()).backward()

    total = flops.count(step)
    unet.eval()
    text_encoder.eval()
    unet.zero_grad(set_to_none=True)
    text_encoder.zero_grad(set_to_none=True)
    return total


def image_flops(pipe, prompt, steps, guidance):
    """FLOPs of generating one image, as generate.py does it."""
    with torch.no_grad():
        return flops.count(lambda: pipe(prompt=[prompt], num_inference_steps=steps, guidance_scale=guidance))


def timing(timings_dir, step):
    path = timings_dir / f"{step}.json"
    return json.loads(path.read_text()) if path.exists() else {"note": f"no {path}: run this step with scripts/datadream.sh"}


def main(argv=None):
    args = parse_args(argv)
    manual = manual_seconds(args)
    if args.times_only:
        path = args.synthetic_dir / "cost.json"
        if not path.exists():
            raise SystemExit(f"No {path}: run this without --times-only first")
        cost = add_times(json.loads(path.read_text()), manual)
        path.write_text(json.dumps(cost, indent=2) + "\n")
        print(f"{path}: GPU seconds {cost['gpu_seconds_total']}")
        for name, part in cost["parts"].items():
            print(f"  {name}: {part.get('seconds', '?')} s ({part.get('seconds_source', 'scripts/datadream.sh timing')})")
        return
    classes = pd.read_csv(args.splits / "classes.csv")
    n_train = len(pd.read_csv(args.splits / "train.csv"))
    prompt = (args.splits / "prompt.txt").read_text().strip().format(classes["name"].iloc[0])
    n_images = len(classes) * args.images_per_class

    print(f"Loading Stable Diffusion from {args.sd} on {args.device}")
    parts, pipe = load_parts(args.sd, args.device)
    add_lora(parts, args.rank)
    sample = training_sample_flops(parts, prompt, args.resolution, args.device)
    datadream_image = image_flops(pipe, prompt, args.inference_steps, args.guidance_scale)

    common = {"counted": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit": tracking._git("rev-parse", "HEAD"),
              "datadream_commit": tracking._git("rev-parse", "HEAD", cwd=ROOT / "DataDream"),
              "splits_md5": tracking.splits_md5(args.splits),
              "method": "torch.utils.flop_counter (2 FLOPs per multiply-add; matmul, conv, attention)",
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    training = {"flops": sample * args.epochs * n_train, "flops_per_sample": sample,
                "samples": args.epochs * n_train, "epochs": args.epochs, "real_images": n_train,
                "resolution": args.resolution, **timing(args.timings, "train")}
    sets = {
        args.synthetic_dir: {"set": "datadream", "parts": {
            "datadream_training": training,
            "generation": {"flops": datadream_image * n_images, "flops_per_image": datadream_image,
                           "images": n_images, **timing(args.timings, "generate")}}},
    }
    for folder, cost in sets.items():
        cost["flops_total"] = sum(part["flops"] for part in cost["parts"].values())
        add_times(cost, manual)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cost.json").write_text(json.dumps({**cost, **common}, indent=2) + "\n")
        print(f"{cost['set']}: {cost['flops_total']:.3e} FLOPs -> {folder / 'cost.json'}")
        for name, part in cost["parts"].items():
            unit = part.get("flops_per_sample") or part["flops_per_image"]
            print(f"  {name}: {part['flops']:.3e} FLOPs ({unit:.3e} each), {part.get('seconds', '?')} s")


if __name__ == "__main__":
    main()
