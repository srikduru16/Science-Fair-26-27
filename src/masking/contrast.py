"""Train a multi-label head to rank target positives ahead of other findings."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import LABELS
from .experiment import extract_training_features, mean_average_precision, score


def other_finding_negatives(labels):
    """Flag target-negative rows with at least one other recorded target finding."""
    return (labels == 0) & (labels.sum(1)[:, None] > 0)


def contrast_folds(labels, patients, seed):
    targets = labels.numpy()
    other_negatives = other_finding_negatives(targets)
    rarest = int(targets.sum(axis=0).argmin())
    for offset in range(16):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + offset)
        folds = list(splitter.split(targets, targets[:, rarest], groups=patients))
        if all(targets[part].any(axis=0).all() and other_negatives[part].any(axis=0).all()
               for fold in folds for part in fold):
            return folds
    raise ValueError("Could not create three patient-disjoint training folds with target and other-finding cases.")


def train_head(features, truth, strength, config, device):
    torch.manual_seed(config["seed"])
    generator = torch.Generator(device=device).manual_seed(config["seed"])
    head = nn.Linear(features.shape[1], len(LABELS)).to(device)
    nn.init.zeros_(head.bias)
    features, truth = features.to(device), truth.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"])
    negatives = other_finding_negatives(truth)
    pairs = [(truth[:, i].nonzero().flatten(), negatives[:, i].nonzero().flatten())
             for i in range(len(LABELS))]
    if any(not len(positive) or not len(negative) for positive, negative in pairs):
        raise ValueError("Training needs target-positive and other-finding negative cases for every label.")
    positives = truth.sum(dim=0)
    weights = ((len(truth) - positives) / positives).sqrt().clamp_min(1)

    for _ in range(config["epochs"]):
        optimizer.zero_grad()
        logits = head(features)
        loss = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=weights)
        if strength:
            terms = []
            for index, (positive, negative) in enumerate(pairs):
                p = positive[torch.randint(len(positive), (128,), device=device, generator=generator)]
                n = negative[torch.randint(len(negative), (128,), device=device, generator=generator)]
                terms.append(F.softplus(logits[n, index] - logits[p, index]).mean())
            loss = loss + strength * torch.stack(terms).mean()
        loss.backward()
        optimizer.step()
    return head.eval()


@torch.inference_mode()
def probabilities(head, features, device):
    return head(features.to(device)).sigmoid().cpu().numpy()


def other_finding_metrics(truth, scores):
    negatives = other_finding_negatives(truth)
    metrics = {}
    for index, label in enumerate(LABELS):
        positive = truth[:, index] == 1
        other_negative = negatives[:, index]
        relevant = positive | other_negative
        auc = (roc_auc_score(truth[relevant, index], scores[relevant, index])
               if positive.any() and other_negative.any() else None)
        metrics[label] = {
            "positive_images": int(positive.sum()),
            "other_finding_negative_images": int(other_negative.sum()),
            "roc_auc": auc,
        }
    return metrics


def fit_contrast_head(model, training, validation, config, device):
    features, labels = extract_training_features(model, training, device).tensors
    validation_features = extract_training_features(model, validation, device, split="validation")
    patients = training.dataset.frame.patient.to_numpy()
    folds = contrast_folds(labels, patients, config["seed"])
    strength_scores = {}
    for strength in (0.0, 0.15, 0.4, 0.8):
        fold_scores = []
        for train, check in folds:
            head = train_head(features[train], labels[train], strength, config, device)
            fold_scores.append(average_precision_score(
                labels[check].numpy(), probabilities(head, features[check], device), average="macro",
            ))
        strength_scores[strength] = float(np.mean(fold_scores))
        print(f"Contrast weight {strength:g}: training-fold mean AP {strength_scores[strength]:.4f}.",
              flush=True)
    selected_strength = max(strength_scores, key=strength_scores.get)
    print(f"Refitting on all training images with contrast weight {selected_strength:g}.", flush=True)
    candidate = train_head(features, labels, selected_strength, config, device)
    cached_validation = DataLoader(validation_features, batch_size=config["batch_size"])
    original_report = score(model.classifier, cached_validation, device)
    candidate_report = score(candidate, cached_validation, device)
    original_ap = mean_average_precision(original_report)
    candidate_ap = mean_average_precision(candidate_report)
    features_val, labels_val = validation_features.tensors
    original_other = other_finding_metrics(labels_val.numpy(), probabilities(model.classifier, features_val, device))
    candidate_other = other_finding_metrics(labels_val.numpy(), probabilities(candidate, features_val, device))
    print(f"Mean validation AP: starting {original_ap:.4f}, candidate {candidate_ap:.4f}.", flush=True)
    for label in LABELS:
        baseline, updated = original_other[label], candidate_other[label]
        print(f"{label} against other findings: AUC {baseline['roc_auc']} -> {updated['roc_auc']} "
              f"({baseline['positive_images']} positives, "
              f"{baseline['other_finding_negative_images']} other-finding negatives).", flush=True)
    improved = candidate_ap > original_ap
    if improved:
        model.classifier.load_state_dict(candidate.state_dict())
    print(f"Selected {'candidate' if improved else 'starting checkpoint'}.", flush=True)
    return {
        **(candidate_report if improved else original_report),
        "starting_mean_average_precision": original_ap,
        "candidate_mean_average_precision": candidate_ap,
        "candidate_average_precision": candidate_report["average_precision"],
        "selected_head": "candidate" if improved else "original",
        "selected_contrast_weight": selected_strength,
        "training_fold_mean_average_precision": strength_scores,
        "other_finding_validation": {"original": original_other, "candidate": candidate_other},
    }
