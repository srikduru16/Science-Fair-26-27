# How we train and compare the models

## What the project tests

Our question is how much space to keep around the lungs so an X-ray classifier retains useful disease information while becoming less sensitive to a background distraction. A lung mask defines what the classifier can see. Expanding the mask changes that visible area.

We train seven independent classifiers with the same DenseNet-121 architecture and training settings. Each sees the same patients and disease labels, but its images use one of seven conditions: a 0% mask, 5%, 10%, 15%, 20%, or 25% expansion, or the unmasked X-ray. The percentages are radii measured against the resized original lung mask's bounding-box width. A single image can have more than one label. We predict Pneumonia, Effusion, and Cardiomegaly.

Patients are divided into training, validation, and test groups. Every condition uses the same split. Images from a patient stay together, so the model is evaluated on different patients from those used for training.

## Where we are

Ahmed completed the 500-image sweep on the seed-47 patient split. No margin met the validation targets, so the held-out test scored the unmasked model. See [PILOT_RESULTS.md](PILOT_RESULTS.md) for the submission summary and [PROGRESS.md](PROGRESS.md) for the run history.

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

Ahmed's completed run already has a seed-47 manifest. Reuse that file to reproduce the pilot. For a fresh 500-image run without an existing manifest, prepare a patient-level split:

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

## See the scores for one X-ray

With Drive mounted and the project installed, run this Colab cell. It updates the checkout, takes the first test X-ray in the saved split, and loads the unmasked checkpoint you already trained.

```python
import csv
import os
import subprocess
import sys
from pathlib import Path

repo = Path("/content/Science-Fair-26-27")
if not (repo / "src" / "masking").is_dir():
    raise FileNotFoundError("Run the repository setup cell above first.")
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

root = Path("/content/drive/MyDrive")
pilot = root / "masking-pilot"
manifest = pilot / "pilot.csv"
with manifest.open() as file:
    image = next(row["image"] for row in csv.DictReader(file) if row["split"] == "test")

subprocess.run(
    [
        sys.executable, "-m", "masking", "predict",
        "--images", str(root / "images_001"),
        "--masks", str(root / "lung_masks_pilot500"),
        "--manifest", str(manifest),
        "--run", str(pilot / "run"),
        "--image", image,
    ],
    cwd=repo,
    env={**os.environ, "PYTHONPATH": str(repo / "src")},
    check=True,
)
```

`model_scores` shows one score from 0 to 1 for each disease. Higher scores mean the model ranked the finding as more likely. These are uncalibrated research scores. `reference_labels` shows the dataset's existing labels, where 1 means the finding was recorded and 0 means it was absent from the labels. Use the example to see what the model outputs. Use the held-out results to judge performance across cases.

## Optional training for rare labels

For a follow-up, `--balance-labels` gives mistakes on rare positive labels more weight during training. For each label the positive weight is the square root of the training negatives divided by the training positives, with a minimum of 1. Every mask condition uses the same training-only weights, which are saved in `config.json`.

```python
run_project("sweep", "--run", output / "run-balanced", "--balance-labels")
```

Use a new run folder and keep the completed pilot and its reports as your reference. Use a fresh test group when measuring generalization after selecting a training recipe. This option can change how the model learns from rare positives. Its real-data effect remains to be measured.

## Improve the whole-image model

Start with a GPU Colab runtime, mounted Drive, and the repository setup cell above. This follow-up compares two training recipes on the same larger split. The first starts with random weights. The second starts with ImageNet weights and gives rare positive labels extra weight. This comparison measures the two changes together.

### Plan the split

Run this cell with the 4,999 images and their CSV in the same locations used for the pilot. It uses a new folder and makes a fixed split before training. Every patient from the pilot who is in the new manifest is assigned to training. The code reserves roughly 15% of the full cohort's patients for each of validation and test, and requires at least five distinct positive patients for each label in each split. Five is a feasibility floor. Larger counts will give more reliable scores.

```python
import json
import os
import subprocess
import sys
from pathlib import Path

repo = Path("/content/Science-Fair-26-27")
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
root = Path("/content/drive/MyDrive")
output = root / "masking-followup"
manifest = output / "split.csv"

def followup(command, *options):
    subprocess.run(
        [
            sys.executable, "-m", "masking", command,
            "--images", str(root / "images_001"),
            "--manifest", str(manifest), *map(str, options),
        ],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        check=True,
    )

if not manifest.exists():
    followup(
        "prepare", "--metadata", root / "images_001_metadata.csv",
        "--prior-manifest", root / "masking-pilot" / "pilot.csv",
        "--limit", 4999, "--min-positive-patients", 5, "--seed", 42,
    )
else:
    print(f"Reusing {manifest}")
```

Review the printed positive patient counts before starting training. If the planner cannot meet the minimum, add more eligible positive patients before proceeding. Keep the saved manifest fixed across recipes.

### Train a faster model

Use this when you want one trained model and a validation score sooner. It uses ImageNet weights, keeps the feature layers fixed, and learns a new three-label scoring layer from all training X-rays. The slowest step is reading the X-rays from Drive and extracting their features once at 160 × 160 pixels. The twelve training passes after that use the cached features in memory. This run saves under `masking-followup/imagenet-fast`.

Stop the old training cell if it is still running. With Drive mounted and the project setup cell complete, run:

```python
import json
import os
import subprocess
import sys
from pathlib import Path

repo = Path("/content/Science-Fair-26-27")
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
root = Path("/content/drive/MyDrive")
output = root / "masking-followup"
run_dir = output / "imagenet-fast"

command = [
    sys.executable, "-u", "-m", "masking", "sweep",
    "--images", str(root / "images_001"),
    "--manifest", str(output / "split.csv"),
    "--run", str(run_dir),
    "--baseline-only", "--imagenet", "--train-head-only", "--balance-labels",
    "--epochs", "12", "--size", "160", "--batch-size", "32", "--learning-rate", "0.001",
]
with subprocess.Popen(
    command, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo / "src")},
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
) as process:
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        process.terminate()
        raise
    if process.wait():
        raise RuntimeError("Training stopped. See the error above.")

scores = json.loads((run_dir / "validation.json").read_text())["conditions"]["unmasked"]
ap = scores["average_precision"]
print("Validation ROC-AUC:", scores["roc_auc"])
print("Validation average precision:", ap)
print(f"Mean validation average precision: {sum(ap.values()) / len(ap):.4f}")
```

Check the progress messages during feature extraction. The validation scores will show how this faster model performs on the follow-up split. A held-out test can follow once the training recipe is fixed.

### Fine-tune the faster model

Use this after completing `imagenet-fast` and before scoring the held-out test. It starts with the saved scoring layer and adjusts the last DenseNet block and scoring layer for one pass through the training X-rays. The code scores both versions on the same validation split and saves the one with higher mean average precision. If the scores tie, it keeps the starting checkpoint. Both checkpoints remain in Drive.

With Drive mounted and the project setup cell complete, run:

```python
import json
import os
import subprocess
import sys
from pathlib import Path

repo = Path("/content/Science-Fair-26-27")
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)
root = Path("/content/drive/MyDrive")
output = root / "masking-followup"
run_dir = output / "imagenet-fine"
command = [
    sys.executable, "-u", "-m", "masking", "sweep",
    "--images", str(root / "images_001"),
    "--manifest", str(output / "split.csv"),
    "--run", str(run_dir),
    "--baseline-only", "--fine-tune-from", str(output / "imagenet-fast"),
    "--balance-labels", "--epochs", "1", "--size", "160",
    "--batch-size", "32", "--learning-rate", "0.0001",
]
with subprocess.Popen(
    command, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo / "src")},
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
) as process:
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
    except KeyboardInterrupt:
        process.terminate()
        raise
    if process.wait():
        raise RuntimeError("Fine-tuning stopped. See the error printed above.")

scores = json.loads((run_dir / "validation.json").read_text())["conditions"]["unmasked"]
print("Starting mean AP:", scores["starting_mean_average_precision"])
print("Mean AP after fine-tuning:", scores["epoch_mean_average_precision"])
print("Selected epoch:", scores["selected_epoch"])
print("Selected model's average precision:", scores["average_precision"])
```

Epoch 0 means the original model was kept. Review the per-disease scores alongside the mean. Validation contains only six positive Pneumonia X-rays, so differences can be noisy. Once the recipe is fixed, evaluate the saved selection once on the held-out test.

### Try a regularized scoring layer

This experiment keeps the X-ray feature layers from `imagenet-fast` fixed. It fits three regularized logistic models, one per finding. Three patient-disjoint folds within training select how strongly to penalize large coefficients. Standardization and class weights are computed within each training fold. The final scoring layer is fit on all training X-rays and compared with the starting checkpoint on the same 436 validation X-rays.

In the same Colab notebook with Drive and the project checkout available, run:

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking sweep \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --run /content/drive/MyDrive/masking-followup/imagenet-regularized \
  --regularize-head-from /content/drive/MyDrive/masking-followup/imagenet-fast \
  --baseline-only --size 160 --batch-size 32
```

Read the starting and regularized validation AP printed by the cell. The output folder saves whichever checkpoint performed better on validation. The original held-out results belong to the original checkpoint. A new independent test group would be needed to confirm any validation improvement.

### Try a region-aware scoring layer

The starting model averages the features across the whole image. This experiment pools the same features in a 2 × 2 grid, so the new scoring layer can use information about where a pattern appeared. The validation candidate averages the original and regional logits equally. The blend is fixed before validation.

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking sweep \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --run /content/drive/MyDrive/masking-followup/imagenet-regional \
  --regularize-head-from /content/drive/MyDrive/masking-followup/imagenet-fast \
  --region-aware --baseline-only --size 160 --batch-size 32
```

Compare the starting AP and candidate AP printed by the cell. The whole-image scoring layer is kept if the regional blend ties or scores lower. This experiment uses the same validation set as earlier comparisons. A fresh patient group would be needed to independently test a new winner.

### Test higher-resolution X-rays

The existing model resizes each X-ray to 160 × 160 pixels. Test whether preserving more detail at 320 × 320 helps it rank findings. Refit both sizes on the same GPU, using the same split, initialization, seed, class weighting, optimizer, and 12 scoring-layer epochs. Extracting features at 320 × 320 does more work because there are four times as many input pixels. Completion time depends on the GPU and Drive.

Use the existing Colab notebook with Drive mounted and the project installed. This cell saves two separate checkpoints and compares them on validation only:

```python
from pathlib import Path
import json
import os
import subprocess
import sys

repo = Path("/content/Science-Fair-26-27")
root = Path("/content/drive/MyDrive")
output = root / "masking-followup"
subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"], check=True)

def masking(command, *flags):
    with subprocess.Popen(
        [
            sys.executable, "-u", "-m", "masking", command,
            "--images", str(root / "images_001"),
            "--manifest", str(output / "split.csv"), *map(str, flags),
        ],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
        except KeyboardInterrupt:
            process.terminate()
            raise
        if process.wait():
            raise RuntimeError(f"{command} stopped. See the output above.")

for size in (160, 320):
    print(f"Running {size} × {size}", flush=True)
    masking(
        "sweep", "--run", output / f"resolution-{size}",
        "--baseline-only", "--imagenet", "--train-head-only", "--balance-labels",
        "--epochs", 12, "--size", size, "--batch-size", 32,
        "--learning-rate", 0.001, "--seed", 42,
    )

report_file = output / "resolution-comparison.json"
masking(
    "compare-validation",
    "--reference-run", output / "resolution-160",
    "--run", output / "resolution-320",
    "--output", report_file,
)
mean = json.loads(report_file.read_text())["average_precision"]["mean"]
low, high = mean["paired_patient_interval_95"]
print(f"Mean AP: {mean['reference_ap']:.4f} → {mean['candidate_ap']:.4f}")
print(f"Change: {mean['change']:+.4f}, 95% interval [{low:+.4f}, {high:+.4f}]")
```

The report gives average precision for each finding, the change at 320 × 320, and a 95% interval estimated by resampling the same patients for both models. If the interval spans zero, the observed change is compatible with improvement or decline on this sample. The comparison is exploratory because validation has already guided model development. Keep the completed held-out report with the model that produced it.

### Start from a chest X-ray checkpoint

This run starts with TorchXRayVision's CheXpert-only DenseNet-121 checkpoint. The upstream project documents CheXpert and NIH ChestX-ray14 as separate training sources. This run uses the CheXpert checkpoint. [TorchXRayVision model documentation](https://github.com/mlmed/torchxrayvision)

The frozen feature layers process the training and validation X-rays once at 224 × 224. The scoring layer starts with the checkpoint's Pneumonia, Effusion, and Cardiomegaly weights and adapts to the NIH training split. The command tests the starting head and every fifth training epoch on the existing validation split. It saves the checkpoint with the highest mean validation average precision.

```python
%cd /content/Science-Fair-26-27
%pip install -q torchxrayvision==1.5.7
!git pull --ff-only && PYTHONPATH=src python -u -m masking sweep \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --run /content/drive/MyDrive/masking-followup/chexpert-transfer \
  --baseline-only --chexpert --train-head-only --balance-labels \
  --size 224 --batch-size 32 --epochs 20 --learning-rate 0.0001 --seed 42
```

Read `Unadapted CheXpert mean validation AP` and `Selected CheXpert epoch`. Epoch 0 represents the original CheXpert weights. Report exploratory gains on validation and use a fresh patient group to confirm any new model.

### Teach the scoring layer to distinguish findings

An X-ray can have several findings. The training gives each finding its own score. For each target, the extra ranking term compares X-rays labeled with that target against X-rays labeled with at least one of the other two findings and without the target label. The rest of the training cases still contribute to the ordinary classification loss.

The run caches the selected model's image features. It fits scoring layers with four contrast weights, including zero, and chooses the weight by average precision in three patient-disjoint folds within training. It then refits on all training images and compares one candidate with the original on validation. The report includes overall AP and a separate ROC-AUC for distinguishing target cases from other-finding cases. The latter uses only X-rays with at least one of the three labels.

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking sweep \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --run /content/drive/MyDrive/masking-followup/contrast-head \
  --contrast-head-from /content/drive/MyDrive/masking-followup/imagenet-fast \
  --baseline-only --size 160 --batch-size 32 --epochs 60 --learning-rate 0.003
```

Look for `Mean validation AP`, the three `against other findings` lines, and `Selected`. The code saves the original head if the candidate fails to improve mean validation AP. The original test report stays with the original model. The other-finding comparison uses recorded dataset labels, and an unlisted label can still occur in the image.

### Compare two training recipes

Run this in the same session. The whole-image comparison runs directly on the X-rays. The ImageNet model downloads the official torchvision weights on its first run.

```python
recipes = {
    "random-start": (),
    "imagenet-weighted": ("--imagenet", "--balance-labels"),
}
for name, flags in recipes.items():
    run_dir = output / name
    followup("sweep", "--run", run_dir, "--baseline-only", *flags)
    report = json.loads((run_dir / "validation.json").read_text())
    scores = report["conditions"]["unmasked"]
    ap = scores["average_precision"]
    print(name, "validation AUROC:", scores["roc_auc"])
    print(name, "validation AP:", ap, "mean AP:", sum(ap.values()) / len(ap))
```

Use mean validation average precision as the primary comparison and inspect the three individual label scores. After choosing the recipe, set `chosen` to its folder name and run the held-out test once:

```python
chosen = "REPLACE_WITH_RECIPE_SELECTED_ON_VALIDATION"
if chosen not in recipes:
    raise ValueError("Set chosen to random-start or imagenet-weighted.")
run_dir = output / chosen
if not (run_dir / "heldout.json").is_file():
    followup("evaluate", "--run", run_dir)
print((run_dir / "heldout.json").read_text())
```

This follow-up compares how well the models rank diseases. The synthetic stripe and mask trade-off require a separate sweep with matching masks. To compare the training recipes, use their scores on the same split. The original pilot used a different set of patients.

## Repeat the masking and stripe experiment on 4,999 X-rays

The completed 4,999-image follow-up scored whole images. To test the original masking question on the larger split, start with `masking-followup/split.csv` and train all seven conditions. Fit each scoring layer with the same frozen ImageNet feature extractor, input size, seed, class weighting, and training settings. Each condition is scored on the same validation X-rays with valid masks. The code adds the stripe before applying the mask, and compares paired predictions to measure the mark's effect.

### Generate and review the masks

Use a GPU Colab session. This cell mounts Drive and clones the project if the runtime is fresh. It generates PSPNet masks for all 4,999 images in the saved split, checks their dimensions and pixel values, and creates a preview. Rerunning the cell reuses valid masks. The weights path reuses the cache from the earlier box audit if present.

```python
from google.colab import drive
from pathlib import Path
import subprocess

drive.mount("/content/drive")
repo = Path("/content/Science-Fair-26-27")
if (repo / ".git").is_dir():
    subprocess.run(["git", "pull", "--ff-only"], cwd=repo, check=True)
else:
    subprocess.run([
        "git", "clone",
        "https://github.com/srikduru16/Science-Fair-26-27.git",
        str(repo),
    ], check=True)

%cd /content/Science-Fair-26-27
%pip install -q -r requirements.txt torchxrayvision==1.5.7
!PYTHONPATH=src python -u -m masking segment-masks \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --masks /content/drive/MyDrive/masking-followup/lung-masks \
  --weights-cache /content/drive/MyDrive/masking-box-audit/.torchxrayvision \
  --preview /content/drive/MyDrive/masking-followup/mask-preview.png
```

Look for `Ready: 4,999 masks.` Open the preview in Drive and check that the green broadly covers both lung fields. The preview samples training and validation X-rays. Record the spot-check outcome before training.

If the segmenter reports empty or full masks, rerun mask generation with `--batch-size 1 --usable-manifest /content/drive/MyDrive/masking-followup/split-with-masks.csv`. The existing valid masks are reused. The command retries the missing masks individually and saves a separate split containing the valid cases. It prints any exclusions and checks that every split still contains positive and negative examples for each finding. Keep the original `split.csv` for the whole-image follow-up.

### Run the seven-condition comparison

```python
%cd /content/Science-Fair-26-27
!PYTHONPATH=src python -u -m masking sweep \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split.csv \
  --masks /content/drive/MyDrive/masking-followup/lung-masks \
  --run /content/drive/MyDrive/masking-followup/margin-sweep \
  --imagenet --train-head-only --balance-labels \
  --size 160 --batch-size 32 --epochs 12 --learning-rate 0.001 --seed 42
```

The sweep saves one model per condition. Rerunning the same command in the same setup reuses completed conditions. Read `masking-followup/margin-sweep/validation.json` and `validation.png`. The same validation rule applies: at least 95% of the unmasked ROC-AUC for each boundary finding and at least 90% less stripe-induced prediction shift. Record the eligible stripe-pair count and the selected margin, including a null selection.

If you saved `split-with-masks.csv`, pass that same file as `--manifest` for the entire sweep. Report the final image counts and the number of unusable masks. Use a new `--run` folder if you already created a run using a different manifest.

The existing 410-image test report covers the whole-image follow-up. The new margin comparison is exploratory. Use a fresh patient group for an independent evaluation after choosing a margin. The segmenter's ChestX-Det data come from NIH ChestX-14, so record that possible overlap when discussing how independently the full pipeline was tested. [ChestX-Det dataset](https://github.com/Deepwise-AILab/ChestX-Det-Dataset)

### Check uncertainty in the selected mask result

The 0% mask just cleared the Effusion retention cutoff on validation. This check scores the saved 0% and unmasked checkpoints, then resamples patients as groups, keeping all of each selected patient's X-rays together. Both models use the same draws. The report gives 95% bootstrap intervals for both disease AUC ratios, stripe suppression, and the change in Pneumonia AUC. It also gives the fraction of usable draws that met all three targets. This describes stability on the validation patients used to select the mask. A new patient group is needed for independent confirmation.

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking mask-uncertainty \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split-with-masks.csv \
  --masks /content/drive/MyDrive/masking-followup/lung-masks \
  --run /content/drive/MyDrive/masking-followup/margin-sweep \
  --output /content/drive/MyDrive/masking-followup/margin-sweep/mask-uncertainty.json
```

Draws missing either label outcome for any finding are excluded. If a metric is undefined in some of the remaining draws, its interval uses the finite values. An undefined metric counts as failing the joint rule. Report how many draws contributed to each result. A bootstrap interval that crosses a target means that target's status changes across plausible resamples of this validation set.

### Stress-test the saved mask models

This validation audit compares the saved tight 0% and unmasked checkpoints under 12 stripe variants and two brightness changes. It places the stripe at four locations and uses three intensities at each location. For each trial it reports disease ranking across the full validation set and mean absolute score change on eligible pairs. The trial checks prediction stability under synthetic changes. Independent testing on fresh patients remains open.

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking stress-test \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split-with-masks.csv \
  --masks /content/drive/MyDrive/masking-followup/lung-masks \
  --run /content/drive/MyDrive/masking-followup/margin-sweep \
  --output /content/drive/MyDrive/masking-followup/margin-sweep/stress-test.json \
  --budget-minutes 110
```

The budget is checked between trials. Completed trials are saved in Drive and reused on rerun. A GPU can finish earlier. Use the paired score shift and the disease metrics together when interpreting a trial.

### Make the mask overlay and expansion figures

This cell uses one validation X-ray, its saved mask, and the input size from the completed sweep. By default it picks the example with a fixed seed and shows the 10% expansion. It saves both PNGs in Drive.

```python
%cd /content/Science-Fair-26-27
!git pull --ff-only && PYTHONPATH=src python -u -m masking mask-figures \
  --images /content/drive/MyDrive/images_001 \
  --manifest /content/drive/MyDrive/masking-followup/split-with-masks.csv \
  --masks /content/drive/MyDrive/masking-followup/lung-masks \
  --run /content/drive/MyDrive/masking-followup/margin-sweep \
  --output /content/drive/MyDrive/masking-followup/mask-figures
```

The image on the left of each figure is the same whole X-ray. The green overlay shows the generated mask. In the second figure, black pixels outside each mask show the area set to zero for the model. The larger study selected the 0% mask. The 10% panel illustrates expansion. Share the figures with your teammate through the project Drive.

## How we choose a margin

For each condition, report ROC-AUC and average precision for each disease. ROC-AUC measures how well predictions rank positive cases above negative cases. For Effusion and Cardiomegaly, the current rule requires at least 95% of the unmasked model's ROC-AUC for each condition. For example, 95% of an unmasked ROC-AUC of 0.80 is 0.76.

The shortcut test adds a striped mark in the background and compares predictions with and without it. The target is at least 90% less average prediction change than the unmasked model. The test concerns that specific artificial mark. If the baseline change is tiny, the relative reduction is inconclusive. The smallest margin meeting both boundary-label targets and the shortcut target on validation is selected. No qualifying margin is a valid outcome.

The held-out test provides a final check after selection. Small label counts, noisy labels, and mask errors can make a pilot uncertain. A 500-image run is mainly for checking feasibility. If the run works, inspect label counts and limitations before expanding to 5,000 images, repeating runs, and investigating additional real-world artifacts.

## Check how much of an annotated box each mask keeps

This small audit uses NIH's `BBox_List_2017.csv`. It matches annotated X-rays by filename, generates ChestX-Det PSPNet masks in a separate audit folder, and applies the original pilot's 224 × 224 mask margins. For each box, it measures how much of the in-frame box area stays inside the visible part of the image. It averages multiple boxes for the same finding within an X-ray first, then averages across those X-rays.

With Drive mounted and the project setup complete, run:

```python
%cd /content/Science-Fair-26-27
%pip install -q torchxrayvision==1.5.7
!git pull --ff-only && PYTHONPATH=src python -u -m masking box-audit \
  --images /content/drive/MyDrive/images_001 \
  --boxes /content/drive/MyDrive/BBox_List_2017.csv \
  --output /content/drive/MyDrive/masking-box-audit
```

`coverage-summary.csv` reports the image count and mean box coverage for each finding and margin. Check that `unmasked` gives 100% and coverage is nondecreasing as the margin grows. The boxes are approximate finding locations. Their coverage measures what area remains visible. Effects on model performance require the classification experiment. Keep the per-image CSV and images in the project Drive.

## Share progress

Add the date, completed steps, results or errors, and next action to [PROGRESS.md](PROGRESS.md). Commit and push that update so the rest of the team can see it. Do not put images, patient details, or credentials in GitHub.
