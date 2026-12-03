"""Show the same validation X-ray at two mask margins."""

import hashlib
import random

import matplotlib
import numpy as np

from .data import apply_margin, index_png, read_lung_mask, read_xray
from .experiment import read_manifest, read_run_config


def render_mask_figures(args):
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    config = read_run_config(args.run, manifest_hash)
    frame = read_manifest(args.manifest)
    choices = sorted(frame.loc[frame.split == "validation", "image"])
    filename = args.image or random.Random(42).choice(choices)
    if filename not in choices:
        raise ValueError("Choose an X-ray from the saved validation split.")
    images, masks = index_png(args.images), index_png(args.masks)
    if filename not in images or filename not in masks:
        raise ValueError(f"Missing X-ray or lung mask for {filename}.")
    size = config["size"]
    image, original_size = read_xray(images[filename], size)
    mask = read_lung_mask(masks[filename], size, original_size)
    expanded = apply_margin(mask, args.margin)
    args.output.mkdir(parents=True, exist_ok=True)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, green = "#152B42", "#40586B", "#70ED9C"
    for title, panels, note, filename_out in (
        ("Lung mask overlay",
         (("Whole X-ray", image), ("Generated lung mask", image)),
         "Green shows the area retained by the tight mask.", "lung-mask-overlay.png"),
        ("Mask expansion comparison",
         (("Whole X-ray", image), ("Tight mask · 0%", image * mask),
          (f"Expanded mask · {args.margin}%", image * expanded)),
         "Pixels outside each mask are set to zero.", "mask-expansion-comparison.png"),
    ):
        fig, axes = plt.subplots(1, len(panels), figsize=(len(panels) * 3.1, 4.35),
                                 facecolor="#F6F9FC")
        fig.subplots_adjust(left=0.06, right=0.94, bottom=0.132, top=0.775, wspace=0.075)
        fig.text(0.06, 0.925, title, fontsize=19, fontweight="bold", color=ink)
        fig.text(0.06, 0.865, f"Same validation X-ray · {size} × {size} model input",
                 fontsize=10, color=muted)
        for ax, (label, pixels) in zip(axes, panels):
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(label, fontsize=11, fontweight="bold", color=ink, pad=8)
            ax.axis("off")
        if len(panels) == 2:
            overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
            overlay[..., :3] = (0.2, 1, 0.43)
            overlay[..., 3] = mask * 0.32
            axes[1].imshow(overlay, interpolation="nearest")
            axes[1].contour(mask, levels=[0.5], colors=[green], linewidths=0.9)
        fig.text(0.06, 0.075, note, fontsize=10, color=muted)
        fig.savefig(args.output / filename_out, dpi=230)
        plt.close(fig)
    print(f"Used validation X-ray {filename}. Saved both PNGs in {args.output}.", flush=True)
