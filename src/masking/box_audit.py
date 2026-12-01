"""Measure how lung-mask margins cover NIH ChestX-ray14 annotations."""

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .data import LABELS, MARGINS, apply_margin, index_png

ANNOTATION_SIZE = 1024
AUDIT_SIZE = 224
BOX_COLUMNS = {
    "Image Index": "image", "Finding Label": "finding",
    "Bbox [x": "x", "y": "y", "w": "width", "h]": "height",
}


def read_boxes(csv_path):
    annotations = pd.read_csv(csv_path)
    annotations.columns = annotations.columns.str.strip()
    if not BOX_COLUMNS.keys() <= set(annotations.columns):
        raise ValueError("Expected the NIH BBox_List_2017.csv column names.")
    boxes = annotations[list(BOX_COLUMNS)].rename(columns=BOX_COLUMNS)
    boxes.insert(0, "annotation", annotations.index + 1)
    boxes = boxes.loc[boxes.finding.isin(LABELS)].copy()
    coordinates = ["x", "y", "width", "height"]
    boxes[coordinates] = boxes[coordinates].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(boxes[coordinates]).all().all():
        raise ValueError("Bounding box coordinates must be finite.")
    if (boxes[["width", "height"]] <= 0).any().any():
        raise ValueError("Bounding box dimensions must be positive.")
    return boxes


def box_pixel_areas(x, y, width, height, size):
    """Weight each resized grid cell by its area within the in-frame NIH box."""
    grid = np.arange(size)
    scale = size / ANNOTATION_SIZE
    across = np.clip(np.minimum(grid + 1, (x + width) * scale) - np.maximum(grid, x * scale), 0, 1)
    down = np.clip(np.minimum(grid + 1, (y + height) * scale) - np.maximum(grid, y * scale), 0, 1)
    weights = np.outer(down, across)
    if not weights.any():
        raise ValueError("An annotation is entirely outside the X-ray frame.")
    return weights


def load_segmenter(cache):
    try:
        import torchxrayvision as xrv
    except ImportError as error:
        raise ValueError("Install torchxrayvision==1.5.7 to generate lung masks.") from error
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading the ChestX-Det PSPNet lung segmenter on {device}.", flush=True)
    model = xrv.baseline_models.chestx_det.PSPNet(cache_dir=str(cache)).to(device).eval()
    channels = [model.targets.index(label) for label in ("Left Lung", "Right Lung")]
    return model, channels, device


@torch.inference_mode()
def segment_lungs(image, model, channels, device):
    square = image.resize((512, 512), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.asarray(square, dtype=np.float32))[None, None].to(device)
    logits = model((2 * pixels / 255 - 1) * 1024)[0, channels]
    # A sigmoid probability of at least 0.5 corresponds to a nonnegative logit.
    lungs = (logits >= 0).any(dim=0).cpu().numpy()
    mask = Image.fromarray(lungs.astype(np.uint8) * 255)
    return mask.resize(image.size, Image.Resampling.NEAREST)


def run_box_audit(args):
    images = index_png(args.images)
    annotations = read_boxes(args.boxes)
    matched = annotations.loc[annotations.image.isin(images)]
    if matched.empty:
        raise ValueError("No annotated X-rays for the three findings were found in --images.")
    mask_dir = args.output / "masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    segmenter = None
    rows = []
    print(f"Auditing {len(matched)} boxes on {matched.image.nunique()} unique X-rays.", flush=True)
    for filename, image_boxes in matched.groupby("image", sort=True):
        with Image.open(images[filename]) as source:
            image = source.convert("L")
        mask_path = mask_dir / filename
        if mask_path.is_file():
            with Image.open(mask_path) as source:
                mask = source.convert("L")
        else:
            if segmenter is None:
                segmenter = load_segmenter(args.output / ".torchxrayvision")
            mask = segment_lungs(image, *segmenter)
        if mask.size != image.size or mask.getextrema() != (0, 255):
            raise ValueError(f"Invalid lung mask for {filename}.")
        base_mask = np.asarray(mask.resize((AUDIT_SIZE, AUDIT_SIZE), Image.Resampling.NEAREST)) > 0
        if not base_mask.any() or base_mask.all():
            raise ValueError(f"Mask for {filename} is empty or full after resizing.")
        if not mask_path.exists():
            temporary = mask_path.with_suffix(".tmp")
            mask.save(temporary, format="PNG")
            temporary.replace(mask_path)
        margins = {str(margin): apply_margin(base_mask, margin) for margin in MARGINS}
        for box in image_boxes.itertuples(index=False):
            area = box_pixel_areas(box.x, box.y, box.width, box.height, AUDIT_SIZE)
            for margin, visible in margins.items():
                rows.append({
                    "annotation": box.annotation, "image": filename, "finding": box.finding,
                    "margin": margin, "visible_box_pct": 100 * area[visible].sum() / area.sum(),
                })

    detail = pd.DataFrame(rows)
    per_image = detail.groupby(["finding", "margin", "image"]).visible_box_pct.mean()
    summary = per_image.groupby(["finding", "margin"]).agg(
        images="size", mean_visible_box_pct="mean",
    ).reset_index()
    summary["margin"] = pd.Categorical(summary["margin"], categories=list(map(str, MARGINS)), ordered=True)
    summary = summary.sort_values(["finding", "margin"]).reset_index(drop=True)
    detail.to_csv(args.output / "box-coverage.csv", index=False)
    summary.to_csv(args.output / "coverage-summary.csv", index=False, float_format="%.3f")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.1f}"), flush=True)
