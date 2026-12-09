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


def fresh_patient_pools(frame, prior_manifest, seed, min_positive_patients):
    prior = pd.read_csv(prior_manifest, dtype={"patient": str})
    if "patient" not in prior or prior.empty or prior.patient.isna().any():
        raise ValueError("The prior manifest must contain patient IDs.")
    by_patient = frame.groupby("patient", sort=True)[list(LABELS)]
    positives = by_patient.max()
    negatives = by_patient.min().eq(0)
    fresh = np.flatnonzero(~positives.index.isin(prior.patient))
    group_size = max(1, round(0.15 * len(positives)))
    if len(fresh) < 2 * group_size or len(positives) <= 2 * group_size:
        raise ValueError("Too few fresh patients to reserve validation and test groups.")

    fresh_counts = positives.iloc[fresh].sum()
    if (fresh_counts < 2 * min_positive_patients).any():
        raise ValueError(f"Too few fresh positive patients for both groups: {fresh_counts.to_dict()}.")

    positive_matrix = positives.to_numpy()
    negative_matrix = negatives.to_numpy()
    rng = np.random.default_rng(seed)
    for _ in range(512):
        heldout = rng.permutation(fresh)[:2 * group_size]
        train = np.ones(len(positives), dtype=bool)
        train[heldout] = False
        groups = (np.flatnonzero(train), heldout[:group_size], heldout[group_size:])
        if all((positive_matrix[group].sum(axis=0) >= min_positive_patients).all()
               and negative_matrix[group].any(axis=0).all() for group in groups):
            return tuple(frame[frame.patient.isin(positives.index[group])] for group in groups)
    raise ValueError(
        f"No split met the minimum of {min_positive_patients} positive patients per label "
        "in 512 seeded attempts. Add more eligible positive patients or revise the plan."
    )


def prepare(metadata, images, masks, output, limit, seed, *, prior_manifest=None, min_positive_patients=1):
    if limit < 10:
        raise ValueError("The image limit must be at least 10.")
    if min_positive_patients < 1 or (min_positive_patients != 1 and prior_manifest is None):
        raise ValueError("Use a positive minimum and supply --prior-manifest to set it above 1.")
    frame = pd.read_csv(metadata, dtype={"Patient ID": str})
    frame = frame[["Image Index", "Patient ID", "Finding Labels"]].rename(
        columns={"Image Index": "image", "Patient ID": "patient", "Finding Labels": "findings"}
    )
    if frame.isna().any().any() or frame.image.duplicated().any():
        raise ValueError("Metadata must contain unique image names, patient IDs and findings.")
    available = set(index_png(images))
    if masks is not None:
        available.intersection_update(index_png(masks))
    frame = frame[frame.image.isin(available)].sort_values("image").reset_index(drop=True)
    if len(frame) < limit:
        kind = "image/mask pairs" if masks is not None else "images"
        raise ValueError(f"Requested {limit} images but found {len(frame)} {kind} in metadata.")

    for label in LABELS:
        frame[label] = frame.findings.str.split("|", regex=False).map(lambda findings: int(label in findings))

    # Select the pilot once, then keep every patient's images in one split.
    frame = frame.sample(n=limit, random_state=seed).sort_values("image")
    if prior_manifest is not None:
        pools = fresh_patient_pools(frame, prior_manifest, seed, min_positive_patients)
    else:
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
        if prior_manifest is not None:
            counts = part.groupby("patient")[list(LABELS)].max().sum().to_dict()
            print(f"  positive patients: {counts}")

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


def add_artifact(image, mask, *, opposite=False):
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
    if (left >= width - right) != opposite:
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


def read_xray(path, size):
    with Image.open(path) as source:
        original_size = source.size
        image = np.asarray(source.convert("L").resize((size, size), Image.Resampling.BILINEAR),
                           dtype=np.float32) / 255
    return image, original_size


def read_lung_mask(path, size, original_size):
    with Image.open(path) as source:
        if original_size != source.size:
            raise ValueError(f"Image and mask sizes differ for {path.name}. Align them before training.")
        mask = np.asarray(source.convert("L").resize((size, size), Image.Resampling.NEAREST)) > 0
    if not mask.any() or mask.all():
        raise ValueError(f"Empty or full lung mask for {path.name}.")
    return mask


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
        image, original_size = read_xray(self.images[row.image], self.size)
        labels = row[list(LABELS)].to_numpy(dtype=np.float32)
        if self.masks is None:
            return image[None], labels
        mask = read_lung_mask(self.masks[row.image], self.size, original_size)
        keep = apply_margin(mask, self.margin)
        clean = (image * keep)[None]
        if self.paired:
            marked, eligible = add_artifact(image, mask)
            return clean, (marked * keep)[None], labels, eligible
        return clean, labels
