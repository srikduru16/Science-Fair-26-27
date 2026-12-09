"""Commands for preparing, training, evaluating, and inspecting the pilot."""

import argparse
from pathlib import Path

from .data import LABELS, MARGINS, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    for command in ("prepare", "sweep", "evaluate", "gradcam", "predict", "demo", "compare-validation",
                    "mask-uncertainty", "stress-test"):
        options = commands.add_parser(command)
        options.add_argument("--images", type=Path, required=True)
        options.add_argument("--masks", type=Path,
                             help="Lung masks. May be omitted when planning a split or testing classification only.")
        options.add_argument("--manifest", type=Path, default=Path("data/pilot.csv"))
        if command == "prepare":
            options.add_argument("--metadata", type=Path, required=True)
            options.add_argument("--limit", type=int, default=5000)
            options.add_argument("--seed", type=int, default=42)
            options.add_argument("--prior-manifest", type=Path,
                                 help="Keep patients from this earlier experiment in training.")
            options.add_argument("--min-positive-patients", type=int, default=1,
                                 help="Minimum positive patients per label and split with --prior-manifest.")
        else:
            options.add_argument("--run", type=Path, default=Path("runs/pilot"))
        if command in ("gradcam", "predict"):
            options.add_argument("--image", required=True)
            options.add_argument("--margin", choices=tuple(map(str, MARGINS)),
                                 required=command == "gradcam", default="unmasked")
        if command == "gradcam":
            options.add_argument("--label", choices=LABELS, required=True)
        if command in ("gradcam", "demo", "compare-validation", "mask-uncertainty", "stress-test"):
            options.add_argument("--output", type=Path, required=True)
        if command == "compare-validation":
            options.add_argument("--reference-run", type=Path, required=True)
        if command in ("compare-validation", "mask-uncertainty"):
            options.add_argument("--resamples", type=int, default=2000)
            options.add_argument("--seed", type=int, default=42)
        if command == "mask-uncertainty":
            options.add_argument("--margin", type=int, choices=MARGINS[:-1], default=0)
        if command == "stress-test":
            options.add_argument("--budget-minutes", type=float, default=110)
        if command == "sweep":
            options.add_argument("--epochs", type=int, default=5)
            options.add_argument("--batch-size", type=int, default=16)
            options.add_argument("--size", type=int, default=224)
            options.add_argument("--learning-rate", type=float, default=0.0003)
            options.add_argument("--seed", type=int, default=42)
            initialization = options.add_mutually_exclusive_group()
            initialization.add_argument("--imagenet", action="store_true",
                                        help="Initialize DenseNet with ImageNet weights.")
            initialization.add_argument("--chexpert", action="store_true",
                                        help="Initialize from TorchXRayVision's CheXpert-only checkpoint.")
            options.add_argument("--baseline-only", action="store_true",
                                 help="Train and validate only the whole-image model.")
            options.add_argument("--train-head-only", action="store_true",
                                 help="Reuse frozen pretrained features and train only the disease scoring layer.")
            source = options.add_mutually_exclusive_group()
            source.add_argument("--fine-tune-from", type=Path,
                                help="Initialize the whole-image model from a completed head-only run and tune its last block.")
            source.add_argument("--regularize-head-from", type=Path,
                                help="Fit a regularized scoring layer on the features from a completed head-only run.")
            source.add_argument("--contrast-head-from", type=Path,
                                help="Test training a scoring layer against negatives with another finding.")
            options.add_argument("--region-aware", action="store_true",
                                 help="With --regularize-head-from, also use where features appear in the X-ray.")
            options.add_argument(
                "--balance-labels", action="store_true",
                help="Give rare positive labels more weight using training counts only.",
            )

    audit = commands.add_parser("box-audit", help="Measure annotated box coverage at each mask margin.")
    audit.add_argument("--images", type=Path, required=True)
    audit.add_argument("--boxes", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)

    segment = commands.add_parser("segment-masks", help="Generate lung masks for a saved patient split.")
    segment.add_argument("--images", type=Path, required=True)
    segment.add_argument("--manifest", type=Path, required=True)
    segment.add_argument("--masks", type=Path, required=True)
    segment.add_argument("--weights-cache", type=Path)
    segment.add_argument("--preview", type=Path)
    segment.add_argument(
        "--usable-manifest", type=Path,
        help="Save a separate split that keeps only X-rays with valid masks and preserves patient assignments.",
    )
    segment.add_argument("--batch-size", type=int, default=4)

    figures = commands.add_parser("mask-figures", help="Save an overlay and mask comparison for one validation X-ray.")
    figures.add_argument("--images", type=Path, required=True)
    figures.add_argument("--masks", type=Path, required=True)
    figures.add_argument("--manifest", type=Path, required=True)
    figures.add_argument("--run", type=Path, required=True)
    figures.add_argument("--output", type=Path, required=True)
    figures.add_argument("--margin", type=int, choices=MARGINS[1:-1], default=10)
    figures.add_argument("--image", help="Select a validation filename instead of the fixed-seed example.")

    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.metadata, args.images, args.masks, args.manifest, args.limit, args.seed,
                    prior_manifest=args.prior_manifest, min_positive_patients=args.min_positive_patients)
        elif args.command == "gradcam":
            from .visualize import render

            render(args)
        elif args.command == "predict":
            from .experiment import predict

            predict(args)
        elif args.command == "demo":
            from .visualize import render_demo

            render_demo(args)
        elif args.command == "compare-validation":
            from .comparison import compare_validation

            compare_validation(args)
        elif args.command == "mask-uncertainty":
            from .comparison import mask_uncertainty

            mask_uncertainty(args)
        elif args.command == "stress-test":
            from .stress import run_stress_test

            run_stress_test(args)
        elif args.command == "box-audit":
            from .box_audit import run_box_audit

            run_box_audit(args)
        elif args.command == "segment-masks":
            from .segmentation import run_segmentation

            run_segmentation(args)
        elif args.command == "mask-figures":
            from .mask_figures import render_mask_figures

            render_mask_figures(args)
        else:
            from .experiment import run

            run(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
