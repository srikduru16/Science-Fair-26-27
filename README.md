# The Medical Masking Paradox

A science-fair experiment testing how much extra space around a lung mask helps an X-ray classifier retain signs of Pleural Effusion and Cardiomegaly while limiting sensitivity to a synthetic background mark.

Teammates can start with the [partner handoff](PARTNER_HANDOFF.md) for results CSVs, code, and the matching project Drive paths. Ahmed's [project handoff](AHMED_HANDOFF.md) covers the Colab setup and project history.

Start with [PROJECT.md](PROJECT.md) for the research question and experiment rules. [SKILLS.md](SKILLS.md) covers tools and skills. [Colab instructions](notebooks/pilot_colab.ipynb) cover the GPU workflow.

For a plain-language explanation and step-by-step Colab training instructions, see [TRAINING_GUIDE.md](TRAINING_GUIDE.md).

The completed experiments are summarized in [PILOT_RESULTS.md](PILOT_RESULTS.md).

## Repository layout

| Location | Purpose |
| --- | --- |
| `src/masking/` | Data preparation, mask dilation, training, evaluation, and Grad-CAM |
| `tests/` | Checks for dilation, artifact placement, and the selection rule |
| `notebooks/` | Google Colab entry point |
| `data/` | Local data and split manifests, ignored by Git |
| `runs/` | Local checkpoints, plots, and reports, ignored by Git |

## Before running the real experiment

1. Follow the dataset terms and your fair's rules for secondary medical data. Obtain the NIH ChestX-ray14 metadata and de-identified PNGs from an authorized source. The loader can search nested image directories.
2. Obtain matching binary lung masks from a documented, fixed segmentation method. Use the same filename and pixel dimensions as each X-ray, with zero for background and nonzero for lung. Record the mask software, weights, and any dataset overlap. Review a random sample of mask overlays and record missing or failed masks. This repository expects mask PNGs as inputs.
3. Arrange the inputs as `data/Data_Entry_2017.csv`, `data/images/`, and `data/masks/`. The pilot samples 5,000 images from the intersection of metadata, images, and masks. Each split needs positive and negative examples of all three labels. Check the printed counts, especially for Pneumonia. If counts are too small to support meaningful conclusions, document a revised sampling plan before training.

## Run locally

From the repository root, use Python 3.11 or 3.12. For Linux CPU-only setup, you can install `torch` and `torchvision` from the official PyTorch CPU index first.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -m unittest discover -s tests -v

python -m masking prepare --metadata data/Data_Entry_2017.csv --images data/images --masks data/masks
python -m masking sweep --images data/images --masks data/masks
```

The sweep automatically uses CUDA when available. It saves one checkpoint per condition and can resume completed conditions with the same arguments and run directory. Keep the image and mask files fixed across runs. Review `runs/pilot/validation.json` and `validation.png` before running the final score.

```sh
python -m masking evaluate --images data/images --masks data/masks
```

The held-out report evaluates the unmasked baseline and the selected margin, if any. For a qualitative poster example, choose a validation image before examining its heatmaps, then compare the same image and label across conditions.

```sh
python -m masking gradcam --images data/images --masks data/masks \
  --image 00000001_000.png --label Effusion --margin 10 --output runs/pilot/heatmap.png
```

Replace the example filename with one listed in your manifest. Keep patient images and identifiers out of a public repository and check the dataset terms before displaying examples.

## Automatic change history

[PROGRESS.md](PROGRESS.md) records team milestones, including work outside GitHub. Add an entry and commit and push it whenever you make meaningful progress. Coding assistants are instructed to help record progress and remind teammates to push.

[CHANGELOG.md](CHANGELOG.md) shows the author and message for commits pushed to the main branch. GitHub Actions refreshes this file after each push. Changes need to be committed and pushed before they appear. If you previously enabled this repository's local hooks, run `git config --local --unset core.hooksPath` in your checkout. If the update fails, check the Actions tab for the error and repository settings for Actions write permissions.
