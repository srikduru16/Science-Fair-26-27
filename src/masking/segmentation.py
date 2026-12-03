"""Generate reproducible PSPNet masks for a saved patient split."""

import random

import numpy as np
from PIL import Image
import torch

from .data import LABELS, SPLITS, index_png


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
def segment_lungs(images, model, channels, device):
    pixels = np.stack([
        np.asarray(image.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.float32)
        for image in images
    ])
    inputs = torch.from_numpy(pixels)[:, None].to(device)
    logits = model((2 * inputs / 255 - 1) * 1024)[:, channels]
    # A sigmoid probability of at least 0.5 corresponds to a nonnegative logit.
    lungs = (logits >= 0).any(dim=1).cpu().numpy()
    return [
        Image.fromarray(mask.astype(np.uint8) * 255).resize(image.size, Image.Resampling.NEAREST)
        for mask, image in zip(lungs, images)
    ]


def valid_mask(mask, image_size):
    if mask.size != image_size or mask.mode != "L":
        return False
    bins = mask.histogram()
    return bins[0] > 0 and bins[255] > 0 and not sum(bins[1:255])


def save_preview(frame, images, masks, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(42)
    fig, axes = plt.subplots(2, 6, figsize=(14, 5), squeeze=False)
    for split, row in zip(("train", "validation"), axes):
        names = sorted(frame.loc[frame.split == split, "image"])
        for ax, filename in zip(row, rng.sample(names, min(len(names), len(row)))):
            with Image.open(images[filename]) as image, Image.open(masks / filename) as mask:
                size = (384, 384)
                ax.imshow(image.convert("L").resize(size, Image.Resampling.BILINEAR),
                          cmap="gray", vmin=0, vmax=255)
                lung = np.asarray(mask.resize(size, Image.Resampling.NEAREST)) > 0
                overlay = np.zeros((*lung.shape, 4), dtype=np.float32)
                overlay[..., 1] = 1
                overlay[..., 3] = lung * 0.35
                ax.imshow(overlay)
            ax.set_title(f"{split} · {filename}", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)
    print(f"Saved mask preview: {output}", flush=True)


def save_usable_manifest(frame, path):
    from .experiment import validate_manifest

    validate_manifest(frame)
    csv = frame.to_csv(index=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != csv:
            raise ValueError("The usable manifest would change. Choose a new --usable-manifest path.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(csv)
    for split in SPLITS:
        group = frame.loc[frame.split == split]
        positive_patients = group.groupby("patient")[list(LABELS)].max().sum().to_dict()
        print(f"{split}: {len(group):,} images, {group.patient.nunique():,} patients, "
              f"positive patients {positive_patients}", flush=True)
    print(f"Saved usable split: {path}", flush=True)


def run_segmentation(args):
    from .experiment import read_manifest

    if args.batch_size < 1:
        raise ValueError("Use a positive segmentation batch size.")
    if args.usable_manifest is not None and args.usable_manifest.resolve() == args.manifest.resolve():
        raise ValueError("Choose a different path for --usable-manifest to preserve the original split.")
    images_root = args.images.resolve()
    mask_root = args.masks.resolve()
    if images_root.is_relative_to(mask_root) or mask_root.is_relative_to(images_root):
        raise ValueError("Use separate, non-overlapping directories for X-rays and generated masks.")
    frame = read_manifest(args.manifest)
    images = index_png(args.images)
    filenames = sorted(frame.image)
    missing = set(filenames) - images.keys()
    if missing:
        raise ValueError(f"{len(missing)} X-rays in the split are missing from --images.")
    args.masks.mkdir(parents=True, exist_ok=True)
    cache = args.weights_cache or args.masks.parent / ".torchxrayvision"
    segmenter = None
    failures = []
    print(f"Preparing lung masks for {len(filenames):,} X-rays.", flush=True)
    for start in range(0, len(filenames), args.batch_size):
        current_batch = filenames[start:start + args.batch_size]
        batch_images, destinations = [], []
        for filename in current_batch:
            path = args.masks / filename
            with Image.open(images[filename]) as source:
                if path.is_file():
                    try:
                        with Image.open(path) as saved:
                            if valid_mask(saved, source.size):
                                continue
                    except OSError:
                        pass
                batch_images.append(source.convert("L"))
                destinations.append(path)

        if batch_images:
            if segmenter is None:
                segmenter = load_segmenter(cache)
            masks = segment_lungs(batch_images, *segmenter)
            for image, mask, path in zip(batch_images, masks, destinations):
                if not valid_mask(mask, image.size):
                    failures.append(path.name)
                    continue
                temporary = path.with_suffix(".tmp")
                mask.save(temporary, format="PNG")
                temporary.replace(path)

        checked = start + len(current_batch)
        if checked == len(filenames) or start // 100 != checked // 100:
            print(f"Checked {checked:,}/{len(filenames):,} masks.", flush=True)
    if failures and args.usable_manifest is None:
        raise ValueError(f"{len(failures)} masks were empty or full. First failures: {', '.join(failures[:8])}.")
    usable = frame.loc[~frame.image.isin(failures)]
    if failures:
        print(f"Excluding {len(failures)} X-rays with invalid masks from every condition: "
              f"{', '.join(failures[:8])}.", flush=True)
    if args.usable_manifest is not None:
        save_usable_manifest(usable, args.usable_manifest)
    print(f"Ready: {len(usable):,} masks.", flush=True)
    if args.preview is not None:
        save_preview(usable, images, args.masks, args.preview)
