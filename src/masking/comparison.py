"""Compare ranking on the same validation patients, with paired uncertainty."""

import hashlib

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from .data import LABELS, Xrays, index_png
from .experiment import load_classifier, read_manifest, read_run_config, write_json


@torch.inference_mode()
def validation_predictions(run, config, frame, images, device):
    data = Xrays(frame, images, None, "unmasked", config["size"])
    model = load_classifier(run / "unmasked.pt", device, config)
    loader = DataLoader(data, batch_size=config["batch_size"])
    return np.concatenate([model(batch.to(device)).sigmoid().cpu().numpy() for batch, _ in loader])


def patient_weights(patients, resamples, seed):
    """Use the same resampled patients for both models, retaining all of each patient's images."""
    unique_patients, patient_index = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        draw = rng.integers(len(unique_patients), size=len(unique_patients))
        yield np.bincount(draw, minlength=len(unique_patients))[patient_index]


def paired_patient_intervals(truth, reference, candidate, patients, resamples, seed):
    contrasts = []
    for weights in patient_weights(patients, resamples, seed):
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


@torch.inference_mode()
def masking_predictions(run, config, frame, images, masks, margin, device):
    data = Xrays(frame, images, masks, margin, config["size"], paired=True)
    model = load_classifier(run / f"{margin}.pt", device, config)
    scores, shifts, eligible_pairs = [], [], []
    for clean, marked, _, eligible in DataLoader(data, batch_size=config["batch_size"]):
        original = model(clean.to(device)).sigmoid().cpu().numpy()
        altered = model(marked.to(device)).sigmoid().cpu().numpy()
        scores.append(original)
        shifts.append(np.abs(altered - original).mean(axis=1))
        eligible_pairs.append(eligible.numpy())
    return tuple(np.concatenate(values) for values in (scores, shifts, eligible_pairs))


def mask_statistics(truth, reference, candidate, eligible, weights):
    ref_scores, ref_shifts, _ = reference
    new_scores, new_shifts, _ = candidate
    keep = weights > 0
    ref_auc = roc_auc_score(truth[keep], ref_scores[keep], average=None, sample_weight=weights[keep])
    new_auc = roc_auc_score(truth[keep], new_scores[keep], average=None, sample_weight=weights[keep])
    ratios = np.divide(new_auc[1:], ref_auc[1:], out=np.full(2, np.nan), where=ref_auc[1:] > 0)
    stripe_weights = weights[eligible]
    suppression = np.nan
    if stripe_weights.any():
        baseline = np.average(ref_shifts[eligible], weights=stripe_weights)
        if baseline >= 0.001:
            suppression = 1 - np.average(new_shifts[eligible], weights=stripe_weights) / baseline
    return np.array([*ratios, suppression, new_auc[0] - ref_auc[0]])


def mask_uncertainty(args):
    if args.resamples < 100 or args.masks is None:
        raise ValueError("Supply --masks and request at least 100 resamples.")
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    config = read_run_config(args.run, manifest_hash)
    if config.get("classification_only") or config.get("baseline_only"):
        raise ValueError("Use the run folder from the completed mask-and-stripe sweep.")
    frame = read_manifest(args.manifest)
    frame = frame.loc[frame.split == "validation"]
    images, masks = index_png(args.images), index_png(args.masks)
    if set(frame.image) - (images.keys() & masks.keys()):
        raise ValueError("Some validation X-rays or masks are missing.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scoring margin {args.margin}% and the unmasked baseline on {len(frame)} X-rays.", flush=True)
    reference = masking_predictions(args.run, config, frame, images, masks, "unmasked", device)
    candidate = masking_predictions(args.run, config, frame, images, masks, args.margin, device)
    eligible = reference[2]
    if not eligible.any() or not np.array_equal(eligible, candidate[2]):
        raise ValueError("The two conditions need the same eligible stripe pairs.")
    truth = frame[list(LABELS)].to_numpy()
    point = mask_statistics(truth, reference, candidate, eligible, np.ones(len(frame)))
    draws = []
    print(f"Resampling validation patients {args.resamples:,} times.", flush=True)
    for weights in patient_weights(frame.patient.to_numpy(), args.resamples, args.seed):
        positives = weights @ truth
        if (positives == 0).any() or (positives == weights.sum()).any():
            continue
        draws.append(mask_statistics(truth, reference, candidate, eligible, weights))
    if len(draws) < 100:
        raise ValueError("Too few resamples contained both outcomes for every finding.")
    samples = np.asarray(draws)
    names = ("effusion_auc_ratio", "cardiomegaly_auc_ratio", "stripe_suppression", "pneumonia_auc_change")
    metrics = {}
    for name, value, column in zip(names, point, samples.T):
        finite = column[np.isfinite(column)]
        interval = np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) >= 100 else None
        metrics[name] = {
            "estimate": float(value) if np.isfinite(value) else None,
            "interval_95": interval,
            "resamples_used": len(finite),
        }
        print(f"{name}: {metrics[name]['estimate']}, 95% interval {interval}")
    thresholds = np.array([0.95, 0.95, 0.90])
    fraction = float((samples[:, :3] >= thresholds).all(axis=1).mean())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "split": "validation",
        "margin": args.margin,
        "images": len(frame),
        "patients": frame.patient.nunique(),
        "eligible_stripe_pairs": int(eligible.sum()),
        "resamples_requested": args.resamples,
        "resamples_with_all_label_outcomes": len(draws),
        "seed": args.seed,
        "fraction_meeting_all_targets": fraction,
        "metrics": metrics,
    })
    print(f"All targets met in {fraction:.1%} of usable resamples. Saved {args.output}.", flush=True)
