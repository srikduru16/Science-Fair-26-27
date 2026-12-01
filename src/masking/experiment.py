"""Train matched classifiers, select a margin, and score the held-out split."""

import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import DenseNet121_Weights, densenet121

from .data import LABELS, MARGINS, SPLITS, Xrays, index_png


def read_manifest(path):
    frame = pd.read_csv(path, dtype={"patient": str})
    if (frame.image.duplicated().any() or frame.patient.isna().any()
            or set(frame.split) != set(SPLITS)
            or frame.groupby("patient").split.nunique().max() != 1):
        raise ValueError("Each image must be unique and each patient must belong to one split.")
    for split, part in frame.groupby("split"):
        for label in LABELS:
            if set(part[label]) != {0, 1}:
                raise ValueError(f"{split} needs binary labels with both outcomes for {label}.")
    return frame


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


class ImageNetGrayscaleConv(nn.Conv2d):
    def forward(self, image):
        # Use the mean of the ImageNet RGB means and standard deviations.
        return super().forward((image - 0.449) / 0.226)


def classifier(device, *, imagenet_input=False, weights=None):
    if weights is None:
        model = densenet121(weights=None, num_classes=len(LABELS))
    else:
        model = densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, len(LABELS))
        nn.init.zeros_(model.classifier.bias)
    convolution = ImageNetGrayscaleConv if imagenet_input else nn.Conv2d
    first_layer = convolution(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if weights is not None:
        with torch.no_grad():
            first_layer.weight.copy_(model.features.conv0.weight.sum(dim=1, keepdim=True))
    model.features.conv0 = first_layer
    return model.to(device)


def load_classifier(checkpoint, device, config):
    model = classifier(device, imagenet_input=config.get("initialization") == "imagenet_v1")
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


def train(model, loader, epochs, learning_rate, device, positive_weights=None):
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        print(f"  epoch {epoch + 1}/{epochs}  loss {total / len(loader.dataset):.4f}", flush=True)


@torch.no_grad()
def extract_training_features(model, loader, device):
    model.features.eval()
    features, targets = [], []
    processed = 0
    total = len(loader.dataset)
    print(f"Extracting ImageNet features from {total:,} training X-rays.", flush=True)
    for step, (images, labels) in enumerate(loader, start=1):
        activations = model.features(images.to(device))
        features.append(activations.relu_().mean(dim=(2, 3)).cpu())
        targets.append(labels)
        processed += len(labels)
        if step == 1 or step % 10 == 0 or processed == total:
            print(f"  Features ready for {processed:,}/{total:,} X-rays.", flush=True)
    return TensorDataset(torch.cat(features), torch.cat(targets))


@torch.inference_mode()
def score(model, loader, device):
    model.eval()
    scores, targets, shifts = [], [], []
    paired = loader.dataset.paired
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
    if args.command == "sweep":
        if args.epochs < 1 or args.batch_size < 2 or args.size < 64 or args.learning_rate <= 0:
            raise ValueError("Use epochs >= 1, batch size >= 2, size >= 64, and a positive learning rate.")
        if args.train_head_only and (not args.baseline_only or not args.imagenet or args.masks is not None):
            raise ValueError("Use --train-head-only with --baseline-only and --imagenet, without --masks.")
        config = {
            "manifest_sha256": manifest_hash, "epochs": args.epochs, "batch_size": args.batch_size,
            "size": args.size, "learning_rate": args.learning_rate, "seed": args.seed,
            "torch_version": str(torch.__version__), "device": device.type,
        }
        if args.imagenet:
            config["initialization"] = "imagenet_v1"
        if args.baseline_only:
            config["baseline_only"] = True
            if args.masks is None:
                config["classification_only"] = True
        if args.train_head_only:
            config["train_head_only"] = True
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

    def loader(split, margin):
        training = split == "train"
        dataset = Xrays(frame[frame.split == split], images, masks, margin, config["size"],
                        paired=not training and masks is not None)
        return DataLoader(dataset, batch_size=config["batch_size"], shuffle=training,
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
            model = classifier(
                device, imagenet_input=args.imagenet,
                weights=DenseNet121_Weights.IMAGENET1K_V1 if args.imagenet else None,
            )
            training_loader = loader("train", margin)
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
            results[str(margin)] = score(model, loader("validation", margin), device)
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
