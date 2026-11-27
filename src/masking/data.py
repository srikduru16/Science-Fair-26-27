"""Build fixed patient splits and prepare in-place masked X-rays."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

LABELS = ("Pneumonia", "Effusion", "Cardiomegaly")
SPLITS = ("train", "validation", "test")
MARGINS = (0, 5, 10, 15, 20, 25, "unmasked")


def index_png(root):
    files = {}
    for path in Path(root).rglob("*.png"):
        if path.name in files:
            raise ValueError(f"Duplicate PNG name in {root}: {path.name}")
        files[path.name] = path
    return files


def prepare(metadata, images, masks, output, limit, seed):
    if limit < 10:
        raise ValueError("The image limit must be at least 10.")
    frame = pd.read_csv(metadata, dtype={"Patient ID": str})
    frame = frame[["Image Index", "Patient ID", "Finding Labels"]].rename(
        columns={"Image Index": "image", "Patient ID": "patient", "Finding Labels": "findings"}
    )
    if frame.isna().any().any() or frame.image.duplicated().any():
        raise ValueError("Metadata must contain unique image names, patient IDs and findings.")
    available = index_png(images).keys() & index_png(masks).keys()
    frame = frame[frame.image.isin(available)].sort_values("image").reset_index(drop=True)
    if len(frame) < limit:
        raise ValueError(f"Requested {limit} images but found {len(frame)} image/mask pairs in metadata.")

    for label in LABELS:
        frame[label] = frame.findings.str.split("|", regex=False).map(lambda findings: int(label in findings))

    # Select the pilot once, then keep every patient's images in one split.
    frame = frame.sample(n=limit, random_state=seed).sort_values("image")
    first = GroupShuffleSplit(n_splits=1, train_size=0.70, random_state=seed)
    train, remaining = next(first.split(frame, groups=frame.patient))
    rest = frame.iloc[remaining]
    second = GroupShuffleSplit(n_splits=1, train_size=0.5, random_state=seed + 1)
    validation, test = next(second.split(rest, groups=rest.patient))
    pools = (frame.iloc[train], rest.iloc[validation], rest.iloc[test])
    parts = []
    for split, pool in zip(SPLITS, pools):
        part = pool.assign(split=split)
        degenerate = [label for label in LABELS if part[label].nunique() != 2]
        if degenerate:
            raise ValueError(f"{split} needs positive and negative examples for: {', '.join(degenerate)}")
        parts.append(part)
        print(f"{split}: {len(part)} images, {part.patient.nunique()} patients, "
              f"positive labels {part[list(LABELS)].sum().to_dict()}")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as manifest:
        pd.concat(parts).drop(columns="findings").to_csv(manifest, index=False)


def apply_margin(mask, margin):
    if margin == "unmasked":
        return np.ones_like(mask)
    rows, columns = np.where(mask)
    width = columns.max() - columns.min() + 1
    radius = width * margin / 100
    return distance_transform_edt(~mask) <= radius if margin else mask


def add_artifact(image, mask):
    """Add a fixed barcode-like pattern in background beside the lower lung."""
    height, width = mask.shape
    rows, columns = np.where(mask)
    center = int(np.quantile(rows, 0.75))
    half_height = max(1, height // 32)
    band = slice(max(0, center - half_height), min(height, center + half_height))
    band_rows, band_cols = np.where(mask[band])
    if not len(band_rows):
        return image, False
    left = int(band_cols.min())
    right = int(band_cols.max()) + 1
    mark_width = max(4, width // 14)
    gap = max(1, width // 100)
    if left >= width - right:
        end = left - gap
        start = end - mark_width
    else:
        start = right + gap
        end = start + mark_width
    if start < 0 or end > width:
        return image, False

    modified = image.copy()
    bars = (np.arange(mark_width) // max(1, mark_width // 6)) % 2
    modified[band, start:end] = np.where(bars, 1.0, 0.0)
    return modified, True


class Xrays(Dataset):
    def __init__(self, frame, images, masks, margin, size, paired=False):
        self.frame = frame.reset_index(drop=True)
        self.images = images
        self.masks = masks
        self.margin = margin
        self.size = size
        self.paired = paired

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(self.images[row.image]) as source, Image.open(self.masks[row.image]) as source_mask:
            if source.size != source_mask.size:
                raise ValueError(f"Image and mask sizes differ for {row.image}. Align them before training.")
            size = (self.size, self.size)
            image = np.asarray(source.convert("L").resize(size, Image.Resampling.BILINEAR),
                               dtype=np.float32) / 255
            mask = np.asarray(source_mask.convert("L").resize(size, Image.Resampling.NEAREST)) > 0
        if not mask.any() or mask.all():
            raise ValueError(f"Empty or full lung mask for {row.image}.")
        keep = apply_margin(mask, self.margin)
        clean = (image * keep)[None]
        labels = row[list(LABELS)].to_numpy(dtype=np.float32)
        if self.paired:
            marked, eligible = add_artifact(image, mask)
            return clean, (marked * keep)[None], labels, eligible
        return clean, labels
