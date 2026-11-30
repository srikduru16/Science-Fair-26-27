"""Render a qualitative Grad-CAM overlay for a preselected image."""

import hashlib

import matplotlib
import numpy as np
import torch

from .data import LABELS, Xrays
from .experiment import index_run_inputs, load_classifier, read_manifest, read_run_config


def render(args):
    config = read_run_config(args.run, hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    frame = read_manifest(args.manifest)
    row = frame[frame.image == args.image]
    if row.empty:
        raise ValueError(f"Image {args.image} is absent from the manifest.")
    if row.iloc[0].split == "test" and not (args.run / "heldout.json").exists():
        raise ValueError("Finish held-out evaluation before inspecting test examples.")
    margin = "unmasked" if args.margin == "unmasked" else int(args.margin)
    images, masks = index_run_inputs(args, config)
    dataset = Xrays(row, images, masks, margin, config["size"])
    image, _ = dataset[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(args.run / f"{margin}.pt", device, config)

    pixels = torch.from_numpy(image).unsqueeze(0).to(device)
    features = model.features(pixels)
    activated = features.relu()
    logits = model.classifier(activated.mean(dim=(2, 3)))
    gradient, = torch.autograd.grad(logits[0, LABELS.index(args.label)], features)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (features * weights).sum(dim=1, keepdim=True).relu()
    heat = torch.nn.functional.interpolate(heat, image.shape[-2:], mode="bilinear", align_corners=False)
    heat = heat.detach().cpu().numpy().squeeze()
    if heat.max() > 0:
        heat /= heat.max()

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
    ax.imshow(heat, cmap="inferno", alpha=np.clip(heat * 0.65, 0, 1), vmin=0, vmax=1)
    ax.set_title(f"{args.label} · {args.margin} · Grad-CAM")
    ax.axis("off")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
