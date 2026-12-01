"""Compare ranking on the same validation patients, with paired uncertainty."""

import hashlib

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .data import LABELS, Xrays, index_png
from .experiment import load_classifier, read_manifest, read_run_config, write_json


@torch.inference_mode()
def validation_predictions(run, config, frame, images, device):
    data = Xrays(frame, images, None, "unmasked", config["size"])
    model = load_classifier(run / "unmasked.pt", device, config)
    loader = DataLoader(data, batch_size=config["batch_size"])
    return np.concatenate([model(batch.to(device)).sigmoid().cpu().numpy() for batch, _ in loader])


def paired_patient_intervals(truth, reference, candidate, patients, resamples, seed):
    """Use the same resampled patients for both models, retaining all of each patient's images."""
    unique_patients, patient_index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    contrasts = []
    for _ in range(resamples):
        draw = rng.integers(len(unique_patients), size=len(unique_patients))
        weights = np.bincount(draw, minlength=len(unique_patients))[patient_index]
        positives = weights @ truth
        if (positives == 0).any() or (positives == weights.sum()).any():
            continue
        contrast = (average_precision_score(truth, candidate, average=None, sample_weight=weights)
                    - average_precision_score(truth, reference, average=None, sample_weight=weights))
        contrasts.append([*contrast, contrast.mean()])
    if len(contrasts) < 100:
        raise ValueError("Too few resamples contained both outcomes for every finding.")
    return np.quantile(contrasts, [0.025, 0.975], axis=0).T, len(contrasts)


def compare_validation(args):
    if args.resamples < 100:
        raise ValueError("Use at least 100 requested resamples.")
    if args.masks is not None:
        raise ValueError("compare-validation uses whole-image classification runs without masks.")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    reference_config = read_run_config(args.reference_run, manifest_hash)
    candidate_config = read_run_config(args.run, manifest_hash)
    if not all(config.get("classification_only") for config in (reference_config, candidate_config)):
        raise ValueError("Both runs must be whole-image classification runs without masks.")

    manifest = read_manifest(args.manifest)
    frame = manifest.loc[manifest.split == "validation"]
    images = index_png(args.images)
    if set(frame.image) - images.keys():
        raise ValueError("Some validation X-rays are missing from --images.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scoring both models on {len(frame):,} validation X-rays using {device}.", flush=True)
    reference = validation_predictions(args.reference_run, reference_config, frame, images, device)
    candidate = validation_predictions(args.run, candidate_config, frame, images, device)
    truth = frame[list(LABELS)].to_numpy()
    original_ap = average_precision_score(truth, reference, average=None)
    new_ap = average_precision_score(truth, candidate, average=None)
    print(f"Resampling validation patients {args.resamples:,} times.", flush=True)
    intervals, used = paired_patient_intervals(
        truth, reference, candidate, frame.patient.to_numpy(), args.resamples, args.seed,
    )
    metrics = {}
    for label, original, updated, interval in zip(
        (*LABELS, "mean"), [*original_ap, original_ap.mean()], [*new_ap, new_ap.mean()], intervals,
    ):
        metrics[label] = {
            "reference_ap": float(original),
            "candidate_ap": float(updated),
            "change": float(updated - original),
            "paired_patient_interval_95": interval.tolist(),
        }
        print(f"{label}: {original:.4f} -> {updated:.4f}  "
              f"change {updated - original:+.4f}  95% interval [{interval[0]:+.4f}, {interval[1]:+.4f}]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "split": "validation",
        "manifest_sha256": manifest_hash,
        "images": len(frame),
        "patients": frame.patient.nunique(),
        "positive_patients": frame.groupby("patient")[list(LABELS)].max().sum().to_dict(),
        "reference_input_size": reference_config["size"],
        "candidate_input_size": candidate_config["size"],
        "resamples_requested": args.resamples,
        "resamples_used": used,
        "seed": args.seed,
        "average_precision": metrics,
    })
    print(f"Saved the paired validation comparison to {args.output}", flush=True)
