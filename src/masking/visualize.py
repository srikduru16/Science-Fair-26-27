"""Render a qualitative Grad-CAM overlay for a preselected image."""

import hashlib

import matplotlib
import numpy as np
import torch

from .data import LABELS, Xrays
from .experiment import index_run_inputs, load_classifier, logits_from_features, read_manifest, read_run_config


def explain(model, image, label, device):
    pixels = torch.from_numpy(image).unsqueeze(0).to(device)
    features = model.features(pixels)
    logits = logits_from_features(model, features)
    gradient, = torch.autograd.grad(logits[0, LABELS.index(label)], features)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (features * weights).sum(dim=1, keepdim=True).relu()
    heat = torch.nn.functional.interpolate(heat, image.shape[-2:], mode="bilinear", align_corners=False)
    heat = heat.detach().cpu().numpy().squeeze()
    if heat.max() > 0:
        heat /= heat.max()
    return heat, logits.sigmoid()[0].detach().cpu().numpy()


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

    heat, _ = explain(model, image, args.label, device)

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


def render_demo(args):
    config = read_run_config(args.run, hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    if not (args.run / "heldout.json").is_file():
        raise ValueError("Complete the held-out evaluation before preparing the demo.")
    frame = read_manifest(args.manifest)
    test = frame.loc[frame.split == "test"].sort_values("image")
    images, masks = index_run_inputs(args, config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(args.run / "unmasked.pt", device, config)
    args.output.mkdir(parents=True, exist_ok=True)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, accent, line = "#182B43", "#465E71", "#006D67", "#E1EAF0"
    for focus in LABELS:
        row = test.loc[test[focus] == 1].iloc[:1]
        filename = row.image.iloc[0]
        if filename not in images or (masks is not None and filename not in masks):
            raise ValueError(f"Missing X-ray or required mask for demo case {filename}.")
        image, reference = Xrays(row, images, masks, "unmasked", config["size"])[0]
        heat, scores = explain(model, image, focus, device)

        fig = plt.figure(figsize=(12, 4.9), facecolor="#F7FAFC")
        fig.text(0.044, 0.899, f"{focus} case", color=ink, fontsize=27, fontweight="bold")
        fig.text(0.046, 0.824, f"Held-out case  ·  {filename}", color=muted, fontsize=11)

        original = fig.add_axes([0.045, 0.17, 0.25, 0.55])
        overlay = fig.add_axes([0.324, 0.17, 0.25, 0.55])
        for ax, heading in ((original, "Model input"), (overlay, "Grad-CAM overlay")):
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(heading, color=ink, fontsize=12, fontweight="bold", pad=8)
            ax.axis("off")
        overlay.imshow(heat, cmap="inferno", alpha=heat * 0.65, vmin=0, vmax=1)
        if not heat.any():
            overlay.text(0.5, 0.08, "No positive Grad-CAM regions", transform=overlay.transAxes,
                         color="white", ha="center", fontsize=8.8,
                         bbox={"facecolor": ink, "edgecolor": "none", "alpha": 0.9})

        table = fig.add_axes([0.616, 0.17, 0.335, 0.56])
        table.axis("off")
        table.set_xlim(0, 1)
        table.set_ylim(0, 1)
        for x, alignment, heading in ((0, "left", "Finding"), (0.59, "center", "Model score"),
                                      (1, "right", "Dataset label")):
            table.text(x, 0.95, heading, ha=alignment,
                       color=ink, fontsize=10, fontweight="bold")
        for y, label, score, target in zip((0.76, 0.50, 0.24), LABELS, scores, reference):
            tone = accent if label == focus else ink
            table.hlines(y + 0.095, 0, 1, color=line)
            table.text(0, y, label, color=tone, fontweight="bold", fontsize=11)
            table.text(0.59, y, f"{score:.3f}", ha="center", color=tone, fontsize=10.5)
            table.text(1, y, "Listed" if target else "Unlisted", ha="right", color=muted, fontsize=10)
            table.hlines(y - 0.074, 0, 1, color=line, linewidth=3)
            table.hlines(y - 0.074, 0, score, color=tone, linewidth=3)
        fig.text(0.046, 0.074, "The overlay highlights regions associated with a higher score.",
                 color=muted, fontsize=10)
        fig.text(0.616, 0.074, "Scores range from 0 to 1 and are uncalibrated.", color=muted, fontsize=10)
        fig.savefig(args.output / f"{focus.lower()}.png", dpi=180)
        plt.close(fig)
        print(f"Prepared {focus} demo card.", flush=True)
