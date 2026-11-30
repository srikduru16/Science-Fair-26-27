"""Commands for preparing, training, evaluating, and inspecting the pilot."""

import argparse
from pathlib import Path

from .data import LABELS, MARGINS, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    for command in ("prepare", "sweep", "evaluate", "gradcam", "predict"):
        options = commands.add_parser(command)
        options.add_argument("--images", type=Path, required=True)
        options.add_argument("--masks", type=Path, required=True)
        options.add_argument("--manifest", type=Path, default=Path("data/pilot.csv"))
        if command == "prepare":
            options.add_argument("--metadata", type=Path, required=True)
            options.add_argument("--limit", type=int, default=5000)
            options.add_argument("--seed", type=int, default=42)
        else:
            options.add_argument("--run", type=Path, default=Path("runs/pilot"))
        if command in ("gradcam", "predict"):
            options.add_argument("--image", required=True)
            options.add_argument("--margin", choices=tuple(map(str, MARGINS)),
                                 required=command == "gradcam", default="unmasked")
        if command == "gradcam":
            options.add_argument("--label", choices=LABELS, required=True)
            options.add_argument("--output", type=Path, required=True)
        if command == "sweep":
            options.add_argument("--epochs", type=int, default=5)
            options.add_argument("--batch-size", type=int, default=16)
            options.add_argument("--size", type=int, default=224)
            options.add_argument("--learning-rate", type=float, default=0.0003)
            options.add_argument("--seed", type=int, default=42)
            options.add_argument(
                "--balance-labels", action="store_true",
                help="Give rare positive labels more weight using training counts only.",
            )

    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.metadata, args.images, args.masks, args.manifest, args.limit, args.seed)
        elif args.command == "gradcam":
            from .visualize import render

            render(args)
        elif args.command == "predict":
            from .experiment import predict

            predict(args)
        else:
            from .experiment import run

            run(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
