"""Is the gap between real and DataDream images in the background or in the mushroom?

Each image (real train/val/test photos, DataDream images, augmented real copies) is cut to a
centred square (shorter side 448, twice CLIP's input) and segmented with CLIPSeg (text prompt
"a mushroom", probability > --threshold; if nothing passes, the pixels at least half as likely as
the most likely one). Three views of it go through frozen CLIP ViT-B/16:

  full        the image, as the classifiers see it
  object      the mushroom alone: background filled with CLIP's mean colour, cropped to the
              bounding box of the mask's largest part (made square, 10% margin) and resized to
              224, so the main mushroom fills the frame whatever its size in the photo
  background  the mushroom filled with the mean colour (mask widened by --dilate pixels), the
              rest as it was. The grey hole still shows the mushroom's outline and size.

Measured per view:
  mask_area     share of the square the mask covers; largest_area, the share of its largest
                part (one mushroom); n_parts, parts covering at least 0.2% (framing: are
                DataDream's mushrooms smaller, and more of them?), per set and species
  d_A           proxy A-distance (domain_gap.py) between real photos (train + val) and each of
                synthetic and augmented, over all species and per species, with its balanced error
  probes        part 1's linear probe (head initialised from the zero-shot text embeddings, the
                final runs' settings) trained on one view and tested on real test photos in the
                same view: real_only (scenario 1), alone_<set> (S, and its augmented
                counterpart), mix_<set> (2, 2A); 5 seeds, paired against the full view

Confound: a small mushroom is enlarged more in the object view, so it is blurrier there;
DataDream's mushrooms are smaller, so some of an object-view gap can be resolution, not the
mushroom (largest_area says how much each set is enlarged).

Reading it: if d_A drops for the object view and stays high for the background view, the
gap is mostly background; if it stays high for both, it is in the rendering itself. If
alone_synthetic gains on the object view, the background was diluting the species signal.
The background view's real_only accuracy is how much the habitat alone tells the species.

GPU: ~18,000 images through CLIPSeg and three CLIP passes (cached); the probes then train on
--train-device. writes <out>/views.jpg to check the masks by eye.

    python -m pipelines.analysis.background_test --results results_archive/run2_vm/final     # results/background/
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.stats import ttest_rel
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from pipelines import common, tracking
from pipelines.analysis.domain_gap import proxy_a_distance

VIEWS = ("full", "object", "background")
SETS = ("train", "val", "test", "synthetic", "augmented")
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--synthetic-dir", type=Path, default=Path("data/synthetic"))
    p.add_argument("--augmented-dir", type=Path, default=Path("data/augmented"))
    p.add_argument("--results", type=Path, default=Path("results_archive/run2_vm/final"), help="Run files of the final runs")
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/background"))
    p.add_argument("--out", type=Path, default=Path("results/background"))
    p.add_argument("--segmenter", default="CIDAS/clipseg-rd64-refined")
    p.add_argument("--seg-prompt", default="a mushroom")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("--dilate", type=int, default=15, help="Pixels (at 448) the mask is widened by for the background view")
    p.add_argument("--size", type=int, default=448)
    p.add_argument("--limit", type=int, default=None, help="Images per set, for a quick check")
    p.add_argument("--device", default=common.pick_device())
    p.add_argument("--train-device", default="cpu", help="Where the probes train")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=64)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--grid-species", type=int, default=6)
    return p.parse_args(argv)


# ---------------------------------------------------------------- images

class Squares(Dataset):
    """Images as centred squares (shorter side `size`), uint8, with their labels."""

    def __init__(self, items, size):
        self.items, self.size = items, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        img = TF.center_crop(TF.resize(img, self.size, interpolation=TF.InterpolationMode.BICUBIC), self.size)
        return TF.pil_to_tensor(img), label


def image_items(args, classes):
    """{set: [(path, label)]}, in the order synthetic_quality.py uses."""
    items = {}
    for name in ("train", "val", "test"):
        rows = pd.read_csv(args.splits / f"{name}.csv")
        items[name] = list(zip(rows["path"], rows["label"]))
    for name, folder in (("synthetic", args.synthetic_dir), ("augmented", args.augmented_dir)):
        ds = common.synthetic_dataset(folder, classes, None)
        items[name] = [(path, ds.target_transform(folder_idx)) for path, folder_idx in ds.samples]
    if args.limit:
        items = {k: v[:: max(1, len(v) // args.limit)][: args.limit] for k, v in items.items()}
    return items


class Segmenter:
    """CLIPSeg probability that each pixel shows the prompt, at the input's resolution."""

    def __init__(self, name, prompt, device):
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        proc = CLIPSegProcessor.from_pretrained(name)
        self.model = CLIPSegForImageSegmentation.from_pretrained(name).to(device).eval()
        tokens = proc.tokenizer([prompt], padding=True, return_tensors="pt").to(device)
        with torch.no_grad():  # the text embedding CLIPSeg conditions on; a tensor before transformers 5
            emb = self.model.clip.get_text_features(input_ids=tokens["input_ids"],
                                                    attention_mask=tokens["attention_mask"])
            self.cond = getattr(emb, "pooler_output", emb)
        ip = proc.image_processor
        self.mean = torch.tensor(ip.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=device).view(1, 3, 1, 1)
        size = ip.size
        self.input_size = size["height"] if isinstance(size, dict) and "height" in size else 352

    @torch.no_grad()
    def __call__(self, x):
        """x: float [B, 3, H, W] in 0..1 -> probabilities [B, H, W]."""
        inp = F.interpolate(x, size=(self.input_size,) * 2, mode="bilinear", antialias=True, align_corners=False)
        logits = self.model(pixel_values=(inp - self.mean) / self.std,
                            conditional_embeddings=self.cond.expand(len(x), -1)).logits
        if logits.dim() == 2:
            logits = logits[None]
        return F.interpolate(logits.sigmoid()[:, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]


def masks_from(prob, threshold):
    """Mask above threshold; where empty, the pixels at least half as likely as the most likely."""
    mask = prob > threshold
    empty = ~mask.flatten(1).any(1)
    relative = prob >= 0.5 * prob.flatten(1).max(1).values[:, None, None]
    return torch.where(empty[:, None, None], relative, mask), empty


def mask_parts(mask, min_share=0.002):
    """Per mask: bounding box (y0, y1, x0, x1) of its largest connected part, that part's share of
    the image, and the number of parts covering at least min_share of the image (mushrooms)."""
    boxes, largest, counts = [], [], []
    for m in mask.cpu().numpy():
        labels, n = ndimage.label(m)
        sizes = ndimage.sum(m, labels, range(1, n + 1))
        ys, xs = np.nonzero(labels == int(np.argmax(sizes)) + 1)
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
        largest.append(sizes.max() / m.size)
        counts.append(int((sizes >= min_share * m.size).sum()))
    return boxes, torch.tensor(largest, dtype=torch.float32), torch.tensor(counts)


def make_views(x, mask, boxes, dilate, out=224):
    """x: float [B, 3, S, S] in 0..1, mask: bool [B, S, S], boxes: mask_parts' boxes
    -> {view: float [B, 3, out, out] in 0..1}."""
    b, _, s, _ = x.shape
    grey = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)

    def resize(t):
        return F.interpolate(t, size=(out, out), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)

    k = dilate | 1
    wide = F.max_pool2d(mask[:, None].float(), k, 1, k // 2) > 0
    fg = torch.where(mask[:, None], x, grey)
    canvas = grey.expand(b, 3, 2 * s, 2 * s).clone()  # grey margin, so a square box can run past the edge
    canvas[:, :, s // 2: s // 2 + s, s // 2: s // 2 + s] = fg
    crops = []
    for i, (y0, y1, x0, x1) in enumerate(boxes):  # the largest mushroom fills the frame
        side = max(int(1.1 * max(y1 - y0 + 1, x1 - x0 + 1)), 16)
        cy, cx = int(y0 + y1) // 2 + s // 2, int(x0 + x1) // 2 + s // 2
        top, left = max(cy - side // 2, 0), max(cx - side // 2, 0)
        crops.append(resize(canvas[i: i + 1, :, top: top + side, left: left + side]))
    return {"full": resize(x), "object": torch.cat(crops), "background": resize(torch.where(wide, grey, x))}


def clip_normalise(x):
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def view_features(args):
    """{"features": {set: {view: (x, y)}}, "area": {set: tensor}, "fallback": {set: tensor}, ...}, cached."""
    classes = common.load_classes(args.splits)
    items = image_items(args, classes)
    key = hashlib.md5(json.dumps({
        "splits": tracking.splits_md5(args.splits), "synthetic": tracking.synthetic_md5(args.synthetic_dir),
        "augmented": tracking.synthetic_md5(args.augmented_dir), "segmenter": args.segmenter,
        "prompt": args.seg_prompt, "threshold": args.threshold, "dilate": args.dilate, "size": args.size,
        "limit": args.limit}).encode()).hexdigest()[:12]
    path = args.cache_dir / f"views_{key}.pt"
    if path.exists():
        print(f"Using cached features {path}")
        return torch.load(path, map_location="cpu", weights_only=False)
    model, _ = common.load_clip(args.device)
    clf = common.Classifier(model.visual, torch.nn.Identity())
    seg = Segmenter(args.segmenter, args.seg_prompt, args.device)
    data = {"classes": classes, "items": items, "features": {}, "area": {}, "largest": {}, "parts": {},
            "fallback": {}}
    for name in SETS:
        loader = DataLoader(Squares(items[name], args.size), batch_size=args.eval_batch_size,
                            num_workers=args.num_workers, pin_memory=args.device == "cuda")
        feats, labels, areas, largest, parts, fallbacks = {v: [] for v in VIEWS}, [], [], [], [], []
        with torch.no_grad():
            for images, y in loader:
                x = images.to(args.device).float() / 255
                mask, empty = masks_from(seg(x), args.threshold)
                boxes, big, count = mask_parts(mask)
                for view, imgs in make_views(x, mask, boxes, args.dilate).items():
                    with common.autocast(args.device):
                        feats[view].append(clf.features(clip_normalise(imgs)).float().cpu())
                labels.append(y)
                areas.append(mask.flatten(1).float().mean(1).cpu())
                largest.append(big)
                parts.append(count)
                fallbacks.append(empty.cpu())
        y = torch.cat(labels)
        data["features"][name] = {v: (torch.cat(f), y) for v, f in feats.items()}
        data["area"][name], data["fallback"][name] = torch.cat(areas), torch.cat(fallbacks)
        data["largest"][name], data["parts"][name] = torch.cat(largest), torch.cat(parts)
        print(f"  {name}: {len(y)} images, mask area {data['area'][name].mean():.3f}, largest part "
              f"{data['largest'][name].mean():.3f}, parts {data['parts'][name].float().mean():.1f}, "
              f"fallback masks {data['fallback'][name].float().mean():.1%}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, path)
    return data


def view_grid(args, items, n_species, per_set=2, tile=112):
    """views.jpg: rows = species; per set (train, synthetic, augmented) `per_set` images x 3 views."""
    seg = Segmenter(args.segmenter, args.seg_prompt, args.device)
    sets = ("train", "synthetic", "augmented")
    rows = []
    for c in range(n_species):
        row = []
        for name in sets:
            picks = [p for p, label in items[name] if label == c][:per_set]
            if not picks:
                continue
            x = torch.stack([Squares([(p, c)], args.size)[0][0] for p in picks]).to(args.device).float() / 255
            with torch.no_grad():
                mask, _ = masks_from(seg(x), args.threshold)
                views = make_views(x, mask, mask_parts(mask)[0], args.dilate, out=tile)
            for i in range(len(picks)):
                row += [views[v][i] for v in VIEWS]
        if row:
            rows.append(row)
    width = max(len(r) for r in rows)
    grid = Image.new("RGB", (width * tile, len(rows) * tile), "white")
    for r, row in enumerate(rows):
        for c, t in enumerate(row):
            grid.paste(TF.to_pil_image(t.cpu()), (c * tile, r * tile))
    grid.save(args.out / "views.jpg", quality=90)
    print(f"Wrote {args.out / 'views.jpg'}: per species, {per_set} images each of "
          f"{', '.join(sets)}, each as {' | '.join(VIEWS)}")


# ---------------------------------------------------------------- analysis

def area_table(data):
    rows = []
    for name in SETS:
        y = data["features"][name]["full"][1].numpy()
        area, fb = data["area"][name].numpy(), data["fallback"][name].numpy()
        big, parts = data["largest"][name].numpy(), data["parts"][name].numpy()
        for c, species in enumerate(data["classes"]):
            k = y == c
            if k.any():
                rows.append({"set": name, "label": c, "species": species, "n": int(k.sum()),
                             "mask_area_mean": area[k].mean(), "mask_area_median": np.median(area[k]),
                             "largest_area_mean": big[k].mean(), "largest_area_median": np.median(big[k]),
                             "n_parts_mean": parts[k].mean(), "fallback_share": fb[k].mean()})
    return pd.DataFrame(rows)


def gap_table(data, folds):
    rows = []
    for view in VIEWS:
        real = [data["features"][s][view] for s in ("train", "val")]
        xr, yr = torch.cat([x for x, _ in real]).numpy(), torch.cat([y for _, y in real]).numpy()
        for other in ("synthetic", "augmented"):
            xo, yo = (t.numpy() for t in data["features"][other][view])
            error, d_a = proxy_a_distance(xr, xo, folds, 0)
            rows.append({"view": view, "set": other, "species": "all", "error": error, "d_A": d_a})
            print(f"  d_A real vs {other}, {view}: {d_a:.3f} (error {error:.3f})", flush=True)
            for c, species in enumerate(data["classes"]):
                if (yr == c).sum() >= 2 and (yo == c).sum() >= 2:
                    e, d = proxy_a_distance(xr[yr == c], xo[yo == c], folds, 0)
                    rows.append({"view": view, "set": other, "species": species, "error": e, "d_A": d})
    table = pd.DataFrame(rows)
    per = table[table.species != "all"].groupby(["view", "set"])[["error", "d_A"]].mean()
    per.columns = [f"per_species_{c}_mean" for c in per.columns]
    overall = table[table.species == "all"].set_index(["view", "set"])[["error", "d_A"]]
    return table, overall.join(per).reset_index()


def probes(args, data):
    dev = args.train_device
    ref = json.loads((args.results / "linear_real__helper_synth_seed0.json").read_text())
    s = argparse.Namespace(**ref["settings"])
    s.device = dev
    model, _ = common.load_clip("cpu")
    zeroshot = common.zeroshot_head(model, data["classes"], common.load_prompt(args.splits), "cpu").to(dev)
    del model
    n = len(data["classes"])
    rows = []
    for view in VIEWS:
        f = {k: tuple(t.to(dev) for t in v[view]) for k, v in data["features"].items()}
        test_x, test_y = f["test"]
        plans = {"real_only": [(f["train"], s.real_batch)]}
        for other in ("synthetic", "augmented"):
            plans[f"alone_{other}"] = [(f[other], s.synthetic_batch)]
            plans[f"mix_{other}"] = [(f["train"], s.real_batch), (f[other], s.synthetic_batch)]
        for seed in range(args.seeds):
            for method, sources in plans.items():
                common.seed_everything(seed)
                head = torch.nn.Linear(zeroshot.in_features, n).to(dev)
                head.load_state_dict(zeroshot.state_dict())
                common.train_on_features(head, sources, f["val"], s.linear_steps, s.linear_lr, s, f"{view}_{method}")
                with torch.no_grad():
                    pred = head(test_x).argmax(-1).cpu().numpy()
                y = test_y.cpu().numpy()
                rows.append({"view": view, "method": method, "seed": seed, "accuracy": float((pred == y).mean()) * 100,
                             "macro_f1": float(f1_score(y, pred, average="macro")) * 100})
                print(f"  {view} seed {seed} {method}: {rows[-1]['accuracy']:.2f}", flush=True)
    runs = pd.DataFrame(rows)
    summary = runs.groupby(["view", "method"], sort=False)[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    tests = []
    for method in plans:
        base = runs[(runs.view == "full") & (runs.method == method)].set_index("seed")["accuracy"]
        for view in VIEWS[1:]:
            other = runs[(runs.view == view) & (runs.method == method)].set_index("seed")["accuracy"]
            d = other - base
            tests.append({"comparison": f"{method}: {view} - full", "mean": d.mean(), "std": d.std(),
                          "seeds_better": int((d > 0).sum()), "n": len(d),
                          "p_paired_t": ttest_rel(other, base).pvalue if len(d) > 1 else np.nan})
    return runs, summary.reset_index(), pd.DataFrame(tests)


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    data = view_features(args)
    view_grid(args, data["items"], min(args.grid_species, len(data["classes"])))

    areas = area_table(data)
    areas.to_csv(args.out / "mask_area.csv", index=False)
    overview = areas.groupby("set", sort=False)[["mask_area_mean", "mask_area_median", "largest_area_mean",
                                                 "largest_area_median", "n_parts_mean", "fallback_share"]].mean()
    overview.to_csv(args.out / "mask_area_overview.csv")
    print(overview.round(3).to_string())

    gaps, gap_overview = gap_table(data, args.folds)
    gaps.to_csv(args.out / "gap_by_view.csv", index=False)
    gap_overview.to_csv(args.out / "gap_by_view_overview.csv", index=False)
    print(gap_overview.round(3).to_string(index=False))

    runs, summary, tests = probes(args, data)
    runs.to_csv(args.out / "background_runs.csv", index=False)
    summary.to_csv(args.out / "background_summary.csv", index=False)
    tests.to_csv(args.out / "background_tests.csv", index=False)
    print(summary.round(2).to_string(index=False))
    print(tests.round(3).to_string(index=False))

    args.seed = list(range(args.seeds))
    (args.out / "background_info.json").write_text(
        json.dumps(tracking.provenance(args, args.synthetic_dir), indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
