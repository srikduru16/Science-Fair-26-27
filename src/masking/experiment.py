"""Train matched classifiers, select a margin, and score the held-out split."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import DenseNet121_Weights, densenet121

from .data import LABELS, MARGINS, SPLITS, Xrays, index_png


def read_manifest(path):
    frame = pd.read_csv(path, dtype={"patient": str})
    validate_manifest(frame)
    return frame


def validate_manifest(frame):
    if (frame.image.duplicated().any() or frame.patient.isna().any()
            or set(frame.split) != set(SPLITS)
            or frame.groupby("patient").split.nunique().max() != 1):
        raise ValueError("Each image must be unique and each patient must belong to one split.")
    for split, part in frame.groupby("split"):
        for label in LABELS:
            if set(part[label]) != {0, 1}:
                raise ValueError(f"{split} needs binary labels with both outcomes for {label}.")


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


class ImageNetGrayscaleConv(nn.Conv2d):
    def forward(self, image):
        # Use the mean of the ImageNet RGB means and standard deviations.
        return super().forward((image - 0.449) / 0.226)


class CheXpertGrayscaleConv(nn.Conv2d):
    def forward(self, image):
        return super().forward((2 * image - 1) * 1024)


def region_features(activations):
    return F.adaptive_avg_pool2d(activations, (2, 2)).flatten(1)


class RegionAwareDenseNet(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.features = model.features
        self.classifier = model.classifier
        self.region_classifier = nn.Linear(4 * model.classifier.in_features, len(LABELS))
        self.register_buffer("region_mix", torch.tensor(0.0))

    def forward(self, images):
        return logits_from_features(self, self.features(images))


def logits_from_features(model, features):
    activations = features.relu()
    logits = model.classifier(activations.mean(dim=(2, 3)))
    if isinstance(model, RegionAwareDenseNet):
        regional_logits = model.region_classifier(region_features(activations))
        logits = torch.lerp(logits, regional_logits, model.region_mix)
    return logits


def classifier(device, *, imagenet_input=False, chexpert_input=False, weights=None):
    if weights is None:
        model = densenet121(weights=None, num_classes=len(LABELS))
    else:
        model = densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
        nn.init.zeros_(model.classifier.bias)
    convolution = nn.Conv2d
    if imagenet_input:
        convolution = ImageNetGrayscaleConv
    elif chexpert_input:
        convolution = CheXpertGrayscaleConv
    first_layer = convolution(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if weights is not None:
        with torch.no_grad():
            first_layer.weight.copy_(model.features.conv0.weight.sum(dim=1, keepdim=True))
    model.features.conv0 = first_layer
    return model.to(device)


def chexpert_classifier(device, cache_dir):
    try:
        import torchxrayvision as xrv
    except ImportError as error:
        raise ValueError("Install torchxrayvision==1.5.7 before using --chexpert.") from error

    print("Loading the official TorchXRayVision CheXpert checkpoint.", flush=True)
    source = xrv.models.DenseNet(weights="densenet121-res224-chex", cache_dir=str(cache_dir))
    indices = [source.pathologies.index(label) for label in LABELS]
    model = classifier(device, chexpert_input=True)
    model.features.load_state_dict(source.features.state_dict())
    with torch.no_grad():
        model.classifier.weight.copy_(source.classifier.weight[indices])
        model.classifier.bias.copy_(source.classifier.bias[indices])
    return model


def load_classifier(checkpoint, device, config):
    model = classifier(
        device,
        imagenet_input=config.get("initialization") == "imagenet_v1",
        chexpert_input=config.get("initialization") == "chexpert_xrv_v1",
    )
    if config.get("region_aware"):
        model = RegionAwareDenseNet(model).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def read_run_config(run, manifest_hash):
    config = json.loads((run / "config.json").read_text())
    if config["manifest_sha256"] != manifest_hash:
        raise ValueError("The manifest differs from the one used in the sweep.")
    return config


def index_run_inputs(args, config):
    if config.get("classification_only"):
        if args.masks is not None or getattr(args, "margin", "unmasked") != "unmasked":
            raise ValueError("This run scores whole images without masks. Omit --masks and use unmasked.")
        return index_png(args.images), None
    if args.masks is None:
        raise ValueError("Supply --masks for the masking and synthetic stripe comparison.")
    return index_png(args.images), index_png(args.masks)


@torch.inference_mode()
def predict(args):
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    config = read_run_config(args.run, manifest_hash)
    frame = read_manifest(args.manifest)
    row = frame[frame.image == args.image]
    if row.empty:
        raise ValueError(f"Image {args.image} is absent from the saved split.")
    images, masks = index_run_inputs(args, config)
    if args.image not in images or (masks is not None and args.image not in masks):
        raise ValueError(f"Missing input for {args.image}. Check the X-ray and mask folders.")

    margin = "unmasked" if args.margin == "unmasked" else int(args.margin)
    image, labels = Xrays(row, images, masks, margin, config["size"])[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_classifier(args.run / f"{margin}.pt", device, config)
    inputs = torch.from_numpy(image).unsqueeze(0).to(device)
    scores = model(inputs).sigmoid()[0].tolist()
    print(json.dumps({
        "image": args.image,
        "split": row.iloc[0].split,
        "margin": margin,
        "model_scores": dict(zip(LABELS, scores)),
        "reference_labels": dict(zip(LABELS, labels.astype(int).tolist())),
    }, indent=2, allow_nan=False))


def training_positive_weights(training_frame):
    counts = training_frame[list(LABELS)].sum()
    # Temper inverse-frequency weighting to limit the influence of very rare labels.
    weights = np.sqrt((len(training_frame) - counts) / counts).clip(lower=1.0)
    return weights.to_dict()


def train_epoch(model, loader, optimizer, loss_fn, device, *, show_progress=False):
    total = 0.0
    for batch, (images, labels) in enumerate(loader, start=1):
        optimizer.zero_grad()
        loss = loss_fn(model(images.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
        if show_progress and (batch == 1 or batch % 20 == 0 or batch == len(loader)):
            print(f"  Updated on batch {batch}/{len(loader)}.", flush=True)
    return total / len(loader.dataset)


def train(model, loader, epochs, learning_rate, device, positive_weights=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    model.train()
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, loss_fn, device)
        print(f"  epoch {epoch}/{epochs}  loss {loss:.4f}", flush=True)


@torch.no_grad()
def extract_training_features(model, loader, device, *, regional=False, split="training"):
    model.features.eval()
    features, targets = [], []
    processed = 0
    total = len(loader.dataset)
    print(f"Extracting frozen features from {total:,} {split} X-rays.", flush=True)
    for step, (images, labels) in enumerate(loader, start=1):
        activations = model.features(images.to(device)).relu_()
        pooled = region_features(activations) if regional else activations.mean(dim=(2, 3))
        features.append(pooled.cpu())
        targets.append(labels)
        processed += len(labels)
        if step == 1 or step % 10 == 0 or processed == total:
            print(f"  Features ready for {processed:,}/{total:,} X-rays.", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(targets))


@torch.inference_mode()
def score(model, loader, device):
    model.eval()
    scores, targets, shifts = [], [], []
    paired = getattr(loader.dataset, "paired", False)
    for batch in loader:
        if paired:
            clean, marked, labels, eligible = batch
        else:
            clean, labels = batch
        probabilities = model(clean.to(device)).sigmoid().cpu().numpy()
        targets.append(labels.numpy())
        scores.append(probabilities)
        if paired and eligible.any():
            changes = model(marked.to(device)).sigmoid().cpu().numpy()[eligible.numpy()]
            shifts.append(np.abs(changes - probabilities[eligible.numpy()]))

    if paired and not shifts:
        raise ValueError("No images have room for the synthetic artifact. Check the masks.")
    truth = np.concatenate(targets)
    scores = np.concatenate(scores)
    return {
        "images": len(truth),
        "artifact_pairs": sum(len(batch) for batch in shifts),
        "roc_auc": {label: roc_auc_score(truth[:, i], scores[:, i]) for i, label in enumerate(LABELS)},
        "average_precision": {
            label: average_precision_score(truth[:, i], scores[:, i]) for i, label in enumerate(LABELS)
        },
        "mean_artifact_shift": float(np.concatenate(shifts).mean()) if shifts else None,
    }


def mean_average_precision(report):
    precision = report["average_precision"]
    return sum(precision.values()) / len(precision)


def adapt_chexpert_head(model, training, validation, config, device, positive_weights):
    train_features = extract_training_features(model, training, device)
    validation_features = extract_training_features(model, validation, device, split="validation")
    training = DataLoader(train_features, batch_size=config["batch_size"], shuffle=True,
                          generator=training.generator)
    validation = DataLoader(validation_features, batch_size=config["batch_size"])
    head = model.classifier
    optimizer = torch.optim.AdamW(head.parameters(), lr=config["learning_rate"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    best_report = score(head, validation, device)
    baseline_ap = mean_average_precision(best_report)
    best_epoch, best_ap = 0, baseline_ap
    best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
    print(f"Unadapted CheXpert mean validation AP: {baseline_ap:.4f}", flush=True)
    history = {"0": baseline_ap}
    for epoch in range(1, config["epochs"] + 1):
        head.train()
        loss = train_epoch(head, training, optimizer, loss_fn, device)
        print(f"  epoch {epoch}/{config['epochs']}  loss {loss:.4f}", flush=True)
        if epoch % 5 == 0 or epoch == config["epochs"]:
            report = score(head, validation, device)
            ap = mean_average_precision(report)
            history[str(epoch)] = ap
            print(f"  epoch {epoch} mean validation AP: {ap:.4f}", flush=True)
            if ap > best_ap:
                best_epoch, best_ap, best_report = epoch, ap, report
                best_state = {name: value.detach().clone() for name, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    print(f"Selected CheXpert epoch {best_epoch}, mean validation AP {best_ap:.4f}.", flush=True)
    return {
        **best_report,
        "starting_mean_average_precision": baseline_ap,
        "evaluated_epoch_mean_average_precision": history,
        "selected_epoch": best_epoch,
    }


def grouped_folds(features, labels, patients, seed):
    for offset in range(16):
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + offset)
        folds = list(splitter.split(features, labels, groups=patients))
        if all(len(np.unique(labels[part])) == 2 for fold in folds for part in fold):
            return folds
    raise ValueError("Could not make three patient-disjoint training folds with both label outcomes.")


def fit_regularized_head(model, training, validation, config, device):
    regional = config.get("region_aware", False)
    features, targets = extract_training_features(model, training, device, regional=regional).tensors
    features, targets = features.numpy(), targets.numpy()
    patients = training.dataset.frame.patient.to_numpy()
    starting_report = score(model, validation, device)
    starting_ap = mean_average_precision(starting_report)
    head = model.region_classifier if regional else model.classifier
    starting_weights = {key: value.detach().clone() for key, value in head.state_dict().items()}
    strengths = {}
    print(f"Starting checkpoint mean validation AP: {starting_ap:.4f}", flush=True)

    for index, label in enumerate(LABELS):
        truth = targets[:, index]
        folds = grouped_folds(features, truth, patients, config["seed"])

        def fit(indices, strength):
            labels = truth[indices]
            weight = max(1.0, np.sqrt((len(labels) - labels.sum()) / labels.sum()))
            estimator = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=strength, solver="liblinear", class_weight={0: 1.0, 1: weight},
                                   max_iter=1000, random_state=config["seed"]),
            )
            return estimator.fit(features[indices], labels)

        strengths_to_try = (0.001, 0.01, 0.1)
        cv_scores = []
        for strength in strengths_to_try:
            scores = [average_precision_score(truth[check], fit(train, strength).decision_function(features[check]))
                      for train, check in folds]
            cv_scores.append(np.mean(scores))
        selected = strengths_to_try[int(np.argmax(cv_scores))]
        strengths[label] = selected
        estimator = fit(np.arange(len(truth)), selected)
        scaler, regression = (step for _, step in estimator.steps)
        weights = regression.coef_[0] / scaler.scale_
        bias = regression.intercept_[0] - weights @ scaler.mean_
        with torch.no_grad():
            head.weight[index].copy_(torch.as_tensor(weights, device=device))
            head.bias[index].fill_(bias)
        print(f"{label}: training-fold regularization selected C={selected:g}.", flush=True)

    if regional:
        # Fix the blend before validation so the original features retain a voice.
        model.region_mix.fill_(0.5)
    candidate = score(model, validation, device)
    candidate_ap = mean_average_precision(candidate)
    improved = candidate_ap > starting_ap
    if not improved:
        if regional:
            model.region_mix.zero_()
        head.load_state_dict(starting_weights)
    print(f"Regularized head mean validation AP: {candidate_ap:.4f}.", flush=True)
    print(f"Selected {'regularized head' if improved else 'starting checkpoint'}.", flush=True)
    return {
        **(candidate if improved else starting_report),
        "starting_mean_average_precision": starting_ap,
        "regularized_mean_average_precision": candidate_ap,
        "regularized_average_precision": candidate["average_precision"],
        "regularization_c": strengths,
        "selected_head": "regularized" if improved else "original",
    }


def tune_last_block(model, training, validation, config, device, positive_weights):
    model.requires_grad_(False)
    for layer in (model.features.denseblock4, model.features.norm5, model.classifier):
        layer.requires_grad_(True)
    # Keep the saved batch-normalization statistics fixed during fine-tuning.
    model.eval()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=config["learning_rate"],
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    print("Scoring the starting checkpoint on validation.", flush=True)
    best_report = score(model, validation, device)
    baseline_ap = mean_average_precision(best_report)
    best_epoch, best_ap = 0, baseline_ap
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    history = []
    print(f"Starting checkpoint mean validation AP: {baseline_ap:.4f}", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        loss = train_epoch(model, training, optimizer, loss_fn, device, show_progress=True)
        report = score(model, validation, device)
        ap = mean_average_precision(report)
        history.append(ap)
        print(f"  epoch {epoch}/{config['epochs']}  loss {loss:.4f}  validation AP {ap:.4f}", flush=True)
        if ap > best_ap:
            best_epoch, best_ap, best_report = epoch, ap, report
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    print(f"Selected epoch {best_epoch} (0 means the starting checkpoint), mean AP {best_ap:.4f}.", flush=True)
    return {
        **best_report,
        "starting_mean_average_precision": baseline_ap,
        "epoch_mean_average_precision": history,
        "selected_epoch": best_epoch,
    }


def compare(results):
    baseline = results["unmasked"]
    baseline_shift = baseline["mean_artifact_shift"]
    table = {}
    for margin, result in results.items():
        recovery = {
            label: result["roc_auc"][label] / baseline["roc_auc"][label]
            if baseline["roc_auc"][label] > 0 else None
            for label in ("Effusion", "Cardiomegaly")
        }
        shift = result["mean_artifact_shift"]
        suppression = (1 - shift / baseline_shift
                       if shift is not None and baseline_shift is not None and baseline_shift >= 0.001 else None)
        table[margin] = {
            **result,
            "boundary_auc_ratio": recovery,
            "relative_artifact_suppression": suppression,
            "meets_targets": (
                suppression is not None and suppression >= 0.90
                and all(ratio is not None and ratio >= 0.95 for ratio in recovery.values())
            ),
        }
    return table


def plot_tradeoff(table, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ("Effusion", "Cardiomegaly")
    for margin, row in table.items():
        shift = row["mean_artifact_shift"]
        auc = sum(row["roc_auc"][label] for label in labels) / len(labels)
        ax.scatter(shift, auc)
        ax.annotate("unmasked" if margin == "unmasked" else f"{margin}%",
                    (shift, auc), xytext=(5, 4), textcoords="offset points")
    ax.set(xlabel="Mean absolute probability shift under synthetic artifact",
           ylabel="Mean Effusion and Cardiomegaly ROC-AUC", title="Validation trade-off")
    ax.margins(x=0.20, y=0.15)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run(args):
    args.run.mkdir(parents=True, exist_ok=True)
    print("Reading the saved patient split.", flush=True)
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    frame = read_manifest(args.manifest)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_path = args.run / "config.json"
    positive_weights = None
    source_checkpoint = None
    if args.command == "sweep":
        if args.epochs < 1 or args.batch_size < 2 or args.size < 64 or args.learning_rate <= 0:
            raise ValueError("Use epochs >= 1, batch size >= 2, size >= 64, and a positive learning rate.")
        if args.train_head_only and not (args.imagenet or args.chexpert):
            raise ValueError("Use --train-head-only with a pretrained model.")
        if args.chexpert and (not args.train_head_only or args.size != 224
                              or not args.baseline_only or args.masks is not None):
            raise ValueError("Use --chexpert with --baseline-only, --train-head-only, and --size 224, without masks.")
        config = {
            "manifest_sha256": manifest_hash, "epochs": args.epochs, "batch_size": args.batch_size,
            "size": args.size, "learning_rate": args.learning_rate, "seed": args.seed,
            "torch_version": str(torch.__version__), "device": device.type,
        }
        if args.imagenet:
            config["initialization"] = "imagenet_v1"
        if args.chexpert:
            config["initialization"] = "chexpert_xrv_v1"
        if args.baseline_only:
            config["baseline_only"] = True
            if args.masks is None:
                config["classification_only"] = True
        if args.train_head_only:
            config["train_head_only"] = True
        if args.region_aware:
            if args.regularize_head_from is None:
                raise ValueError("Use --region-aware with --regularize-head-from.")
            config["region_aware"] = True
        source_run = args.fine_tune_from or args.regularize_head_from or args.contrast_head_from
        if source_run is not None:
            if (not config.get("classification_only") or args.train_head_only
                    or source_run.resolve() == args.run.resolve()):
                raise ValueError("Adapting a saved run needs --baseline-only, no masks, and a separate run folder.")
            source_config = read_run_config(source_run, manifest_hash)
            if (not source_config.get("train_head_only") or source_config["size"] != args.size
                    or source_config.get("initialization") != "imagenet_v1"):
                raise ValueError("Use a completed ImageNet head-only run and its original --size.")
            source_checkpoint = source_run / "unmasked.pt"
            method = "regularized_head" if args.regularize_head_from is not None else "fine_tune"
            if args.contrast_head_from is not None:
                method = "contrast_head"
            with source_checkpoint.open("rb") as checkpoint_file:
                config[f"{method}_checkpoint_sha256"] = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
            config["initialization"] = source_config["initialization"]
        if args.balance_labels:
            weights = training_positive_weights(frame[frame.split == "train"])
            config["positive_label_weights"] = weights
            positive_weights = torch.tensor(
                [weights[label] for label in LABELS], dtype=torch.float32, device=device,
            )
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("This run has different settings. Use a new run directory.")
    else:
        config = read_run_config(args.run, manifest_hash)

    print(f"Using {device}. Checking X-ray files.", flush=True)
    images, masks = index_run_inputs(args, config)
    available = images.keys() if masks is None else images.keys() & masks.keys()
    missing = set(frame.image) - available
    if missing:
        raise ValueError(f"{len(missing)} manifest images are missing an X-ray or required mask.")
    if args.command == "sweep" and not config_path.exists():
        write_json(config_path, config)

    def loader(split, margin, *, shuffle=True):
        training = split == "train"
        dataset = Xrays(frame[frame.split == split], images, masks, margin, config["size"],
                        paired=not training and masks is not None)
        return DataLoader(dataset, batch_size=config["batch_size"], shuffle=training and shuffle,
                          generator=torch.Generator().manual_seed(config["seed"]))

    validation_path = args.run / "validation.json"
    if args.command == "sweep":
        results = {}
        margins = ("unmasked",) if args.baseline_only else MARGINS
        for margin in margins:
            checkpoint = args.run / f"{margin}.pt"
            report = args.run / f"{margin}.json"
            if report.exists() and checkpoint.exists():
                results[str(margin)] = json.loads(report.read_text())
                continue
            print(f"Margin {margin}", flush=True)
            torch.manual_seed(config["seed"])
            training_loader = loader(
                "train", margin, shuffle=args.regularize_head_from is None and args.contrast_head_from is None,
            )
            validation_loader = loader("validation", margin)
            if source_checkpoint is not None:
                model = load_classifier(source_checkpoint, device, source_config)
                if args.regularize_head_from is not None:
                    if args.region_aware:
                        model = RegionAwareDenseNet(model).to(device)
                    result = fit_regularized_head(model, training_loader, validation_loader, config, device)
                elif args.contrast_head_from is not None:
                    from .contrast import fit_contrast_head

                    result = fit_contrast_head(model, training_loader, validation_loader, config, device)
                else:
                    result = tune_last_block(model, training_loader, validation_loader,
                                             config, device, positive_weights)
            elif args.chexpert:
                model = chexpert_classifier(device, args.run.parent / ".torchxrayvision")
                result = adapt_chexpert_head(model, training_loader, validation_loader,
                                             config, device, positive_weights)
            else:
                model = classifier(
                    device, imagenet_input=args.imagenet,
                    weights=DenseNet121_Weights.IMAGENET1K_V1 if args.imagenet else None,
                )
                trainable_model = model
                if args.train_head_only:
                    features = extract_training_features(model, training_loader, device)
                    training_loader = DataLoader(features, batch_size=config["batch_size"], shuffle=True,
                                                 generator=training_loader.generator)
                    trainable_model = model.classifier
                    print("Training the disease scoring layer.", flush=True)
                train(trainable_model, training_loader, config["epochs"], config["learning_rate"],
                      device, positive_weights)
                if args.train_head_only:
                    print("Scoring the validation X-rays.", flush=True)
                result = score(model, validation_loader, device)
            results[str(margin)] = result
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
            write_json(report, results[str(margin)])

        table = compare(results)
        selected = next(
            (margin for margin in margins if margin != "unmasked" and table[str(margin)]["meets_targets"]),
            None,
        )
        if masks is not None:
            plot_tradeoff(table, args.run / "validation.png")
        write_json(validation_path, {"selected_margin": selected, "conditions": table})
        if args.baseline_only:
            print("Whole-image validation complete.")
        else:
            print(f"Selected margin: {selected}" if selected is not None else "No margin met both validation targets.")
    else:
        report = args.run / "heldout.json"
        if report.exists():
            raise ValueError(f"Held-out results already exist at {report}.")
        selected = json.loads(validation_path.read_text())["selected_margin"]
        results = {}
        evaluation_margins = ("unmasked",) if selected is None else ("unmasked", selected)
        for margin in evaluation_margins:
            model = load_classifier(args.run / f"{margin}.pt", device, config)
            results[str(margin)] = score(model, loader("test", margin), device)
        write_json(report, {"selected_margin": selected, "conditions": compare(results)})
        print(f"Held-out report: {report}")
