"""Evaluate saved whole-image and tight-mask checkpoints under fixed perturbations."""

import hashlib
import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import LABELS, add_artifact, index_png, read_lung_mask, read_xray
from .experiment import load_classifier, read_manifest, read_run_config, write_json


def stripe_variant(images, masks, upper, opposite, opacity):
    altered, eligible = [], []
    axes = (0,) if upper else ()
    for image, mask in zip(images, masks):
        flipped = np.flip(image, axis=axes)
        marked, valid = add_artifact(flipped, np.flip(mask, axis=axes), opposite=opposite)
        altered.append(image + opacity * (np.flip(marked, axis=axes) - image))
        eligible.append(valid)
    return np.stack(altered), np.asarray(eligible)


@torch.inference_mode()
def score_images(model, images, batch_size, device):
    pixels = torch.from_numpy(images)[:, None]
    return np.concatenate([
        model(batch.to(device)).sigmoid().cpu().numpy()
        for batch in pixels.split(batch_size)
    ])


def summarize(truth, scores, clean_scores, eligible):
    shifts = np.abs(scores[eligible] - clean_scores[eligible])
    return {
        "images": len(truth),
        "eligible_pairs": int(eligible.sum()),
        "roc_auc": dict(zip(LABELS, roc_auc_score(truth, scores, average=None))),
        "average_precision": dict(zip(LABELS, average_precision_score(truth, scores, average=None))),
        "mean_score_shift": float(shifts.mean()) if shifts.size else None,
    }


def run_stress_test(args):
    if args.masks is None or not math.isfinite(args.budget_minutes) or args.budget_minutes <= 0:
        raise ValueError("Supply --masks and a positive, finite time budget.")
    deadline = time.monotonic() + 60 * args.budget_minutes
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    config = read_run_config(args.run, manifest_hash)
    frame = read_manifest(args.manifest)
    frame = frame.loc[frame.split == "validation"]
    images, masks = index_png(args.images), index_png(args.masks)
    if set(frame.image) - (images.keys() & masks.keys()):
        raise ValueError("Some validation X-rays or masks are missing.")
    checkpoints = {name: args.run / f"{name}.pt" for name in ("unmasked", "0")}
    source = {"manifest_sha256": manifest_hash, "size": config["size"], "protocol": 1}
    for name, path in checkpoints.items():
        with path.open("rb") as file:
            source[name] = hashlib.file_digest(file, "sha256").hexdigest()
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report["source"] != source:
            raise ValueError("The saved report belongs to a different run. Choose another --output.")
    else:
        report = {"source": source, "split": "validation", "images": len(frame),
                  "patients": frame.patient.nunique(), "trials": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    variants = [
        (f"stripe_{placement}_{int(opacity * 100)}pct", location, opacity)
        for placement, location in (("original", (False, False)), ("opposite_side", (False, True)),
                                    ("upper", (True, False)), ("upper_opposite", (True, True)))
        for opacity in (0.25, 0.5, 1.0)
    ]
    variants.extend((f"brightness_{int(scale * 100)}pct", None, scale) for scale in (0.8, 1.2))
    remaining = [variant for variant in variants if variant[0] not in report["trials"]]
    if not remaining:
        print(f"All {len(variants)} trials are already saved in {args.output}.", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {len(frame)} validation X-rays and both checkpoints on {device}.", flush=True)
    pixels, base_masks = [], []
    for filename in frame.image:
        image, original_size = read_xray(images[filename], config["size"])
        pixels.append(image)
        base_masks.append(read_lung_mask(masks[filename], config["size"], original_size))
    pixels, base_masks = np.stack(pixels), np.stack(base_masks)
    truth = frame[list(LABELS)].to_numpy()
    models = {name: load_classifier(path, device, config) for name, path in checkpoints.items()}
    views = {"unmasked": np.ones_like(base_masks), "0": base_masks}
    batch_size = config["batch_size"]
    clean = {name: score_images(model, pixels * views[name], batch_size, device)
             for name, model in models.items()}
    report["clean"] = {name: summarize(truth, values, values, np.ones(len(frame), dtype=bool))
                       for name, values in clean.items()}
    write_json(args.output, report)

    for name, location, strength in remaining:
        if time.monotonic() >= deadline:
            print(f"Time budget reached. Saved {len(report['trials'])}/{len(variants)} trials.", flush=True)
            return
        if location is None:
            changed = np.clip(pixels * strength, 0, 1)
            eligible = np.ones(len(frame), dtype=bool)
        else:
            changed, eligible = stripe_variant(pixels, base_masks, *location, strength)
        results = {}
        for condition, model in models.items():
            scores = score_images(model, changed * views[condition], batch_size, device)
            results[condition] = summarize(truth, scores, clean[condition], eligible)
        report["trials"][name] = results
        write_json(args.output, report)
        print(f"{name}: mean shift unmasked {results['unmasked']['mean_score_shift']}, "
              f"tight mask {results['0']['mean_score_shift']}.", flush=True)
    print(f"Saved all {len(variants)} trials to {args.output}.", flush=True)
