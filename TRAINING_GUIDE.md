# How we train and compare the models

## What the project tests

Our question is how much space to keep around the lungs so an X-ray classifier retains useful disease information while becoming less sensitive to a background distraction. A lung mask defines what the classifier can see. Expanding the mask changes that visible area.

We train seven independent classifiers with the same DenseNet-121 architecture and training settings. Each sees the same patients and disease labels, but its images use one of seven conditions: a 0% mask, 5%, 10%, 15%, 20%, or 25% expansion, or the unmasked X-ray. The percentages are radii measured against the resized original lung mask's bounding-box width. A single image can have more than one label. We predict Pneumonia, Effusion, and Cardiomegaly.

Patients are divided into training, validation, and test groups. Every condition uses the same split. Images from a patient stay together, so the model is evaluated on different patients from those used for training.

## Where we are

Ahmed matched 4,999 images to metadata, generated 500 masks that passed basic file checks, and shared 12 random overlays showing broad coverage of both lung fields. The next step is preparing the patient-level splits. Real-data training has not yet run. See [PROGRESS.md](PROGRESS.md) and [AHMED_HANDOFF.md](AHMED_HANDOFF.md) for the latest details and mask method.

## How to run the 500-image pilot in Colab

The training runs on Google's Colab machine. Select **Runtime → Change runtime type → T4 GPU** if available, then connect. A GPU speeds up training; availability and session length vary. The images, masks, metadata, manifest, and results below live on Google Drive so they can survive a Colab disconnect. Keep a copy of results in Drive before ending a session.

Before running, generate and review the masks. Every image needs a PNG mask with the same filename and pixel dimensions. Pixels inside the lungs should be nonzero and the background zero. Check examples and record the segmentation model and any failures. The training code expects these files; it does not generate them.

In a Colab code cell, mount Drive, get the project code, and install its dependencies:

```python
from google.colab import drive
drive.mount("/content/drive")

import os
import subprocess
import sys
from pathlib import Path

repo = Path("/content/Science-Fair-26-27")
if not repo.exists():
    subprocess.run([
        "git", "clone",
        "https://github.com/srikduru16/Science-Fair-26-27.git",
        str(repo),
    ], check=True)
os.environ["PYTHONPATH"] = str(repo / "src")
subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                str(repo / "requirements.txt")], check=True)

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable")
```

If the repo is private, Colab must have authorized access; do not put passwords or tokens in a shared notebook. If reusing a Colab session, check that its repository copy has the desired changes before running.

In the next cell, set the paths to your actual files. The image path is the folder Ahmed reported. The example uses Ahmed's Drive paths. Adjust them if you saved the files elsewhere. The metadata must be the NIH CSV, not its compressed `.gz` file. The names in Drive do not have to match this example.

```python
images = Path("/content/drive/MyDrive/images_001")
masks = Path("/content/drive/MyDrive/lung_masks_pilot500")
metadata = Path("/content/drive/MyDrive/images_001_metadata.csv")
output = Path("/content/drive/MyDrive/masking-pilot")
manifest = output / "pilot.csv"
run_dir = output / "run"
output.mkdir(parents=True, exist_ok=True)

for path in (images, masks, metadata):
    if not path.exists():
        raise FileNotFoundError(f"Update this path: {path}")

def run_project(command, *extra):
    subprocess.run([
        sys.executable, "-m", "masking", command,
        "--images", str(images), "--masks", str(masks),
        "--manifest", str(manifest), *map(str, extra),
    ], cwd=repo, check=True)
```

Once the paths are correct and at least 500 eligible image/mask pairs exist, create the fixed sample and patient-level split:

```python
run_project("prepare", "--metadata", metadata, "--limit", 500, "--seed", 42)
```

The command prints the patient and positive-label counts. Each split needs positive and negative examples for all three conditions; if it fails or counts are very small, discuss and document a better sampling plan. The command creates a manifest and refuses to overwrite an existing one. Keep that manifest for all comparisons.

Train the seven models and score them on validation:

```python
run_project("sweep", "--run", run_dir)
```

The defaults are five epochs per condition and 224 × 224 images. Training time depends on the GPU and Colab limits. Checkpoints and validation reports are saved to Drive. If the runtime disconnects, remount Drive and run the setup and path cells again, then rerun the sweep with the same manifest, paths, settings, and unchanged images and masks. Completed conditions can be reused.

Open `validation.json` and `validation.png` in the run folder. After freezing the settings and validation choice, run the held-out evaluation once:

```python
run_project("evaluate", "--run", run_dir)
print((run_dir / "heldout.json").read_text())
```

If no margin met the validation targets, the report evaluates the unmasked baseline and records that no margin was selected. Keep the test group held out during model selection.

## How we choose a margin

For each condition, report ROC-AUC and average precision for each disease. ROC-AUC measures how well predictions rank positive cases above negative cases. For Effusion and Cardiomegaly, the current rule requires at least 95% of the unmasked model's ROC-AUC for each condition. For example, 95% of an unmasked ROC-AUC of 0.80 is 0.76.

The shortcut test adds a striped mark in the background and compares predictions with and without it. The target is at least 90% less average prediction change than the unmasked model. The test concerns that specific artificial mark. If the baseline change is tiny, the relative reduction is inconclusive. The smallest margin meeting both boundary-label targets and the shortcut target on validation is selected. No qualifying margin is a valid outcome.

The held-out test provides a final check after selection. Small label counts, noisy labels, and mask errors can make a pilot uncertain. A 500-image run is mainly for checking feasibility. If the run works, inspect label counts and limitations before expanding to 5,000 images, repeating runs, and investigating additional real-world artifacts.

## Share progress

Add the date, completed steps, results or errors, and next action to [PROGRESS.md](PROGRESS.md). Commit and push that update so the rest of the team can see it. Do not put images, patient details, or credentials in GitHub.
