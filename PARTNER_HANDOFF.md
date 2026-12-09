# Start here for the team handoff

The larger masking experiment selected the **tight 0% mask** on 436 validation X-rays and 432 eligible stripe pairs. It retained 95.6% of the unmasked Effusion ROC-AUC, raised Cardiomegaly ROC-AUC from 0.727 to 0.886, and reduced the measured stripe shift to zero. Pneumonia ROC-AUC fell from 0.858 to 0.517. The 410-image held-out report covers the separately trained whole-image model. An independent test of the tight mask remains open. [Full results](PILOT_RESULTS.md)

## Find the results and code

| Use | File |
| --- | --- |
| Research question, controls, methods, and selection criteria | [Project design](PROJECT.md) |
| Results, interpretation, and limitations | [Results write-up](PILOT_RESULTS.md) |
| Implementation for the code log | [Python source](src/masking/) |
| Repeat the runs or generate the two mask pictures in Colab | [Training guide](TRAINING_GUIDE.md) |
| Run the whole-image model demo | [Judges' notebook](notebooks/judges_demo.ipynb) |
| See when each experiment was done | [Team progress](PROGRESS.md) and [changelog](CHANGELOG.md) |

The [one-page results handout](presentation/science-fair-results.pdf) summarizes the 500-image pilot and the whole-image follow-up. Use the [larger masking results](PILOT_RESULTS.md#larger-masking-and-stripe-experiment) for the latest margin comparison.

The [patient-level uncertainty check](TRAINING_GUIDE.md#check-uncertainty-in-the-selected-mask-result) uses the saved tight-mask and unmasked models. Its NIH results are pending in Colab.

## Use the results in a spreadsheet

| Download | Contents |
| --- | --- |
| [Masking validation CSV](results/masking-validation.csv) | All seven settings from both masking sweeps, including disease scores, stripe measurements, and selection flags |
| [Held-out CSV](results/heldout.csv) | ROC-AUC and average precision for the two completed unmasked test runs |
| [Box-coverage CSV](results/box-coverage.csv) | Mean visible box area by finding and margin across the 13 annotated X-rays |
| [Training comparisons CSV](results/training-comparisons.csv) | Mean validation average precision for the follow-up model experiments |
| [Finding distinction CSV](results/finding-distinction.csv) | How well each model ranked a finding against cases with the other findings |
| [Split counts CSV](results/split-counts.csv) | Images, patients, and available label counts for the original pilot and whole-image splits |

The tables come from Ahmed's Colab reports and the confirmed counts in the project log. `mean_artifact_shift` is a difference in predicted probability on a 0–1 scale. Multiply by 100 to express it in percentage points. `relative_artifact_suppression` and the AUC ratios are relative to the unmasked condition in the same study. A negative suppression value means the stripe produced a larger shift. `mean_visible_box_pct` is already a percentage. Blank cells indicate unreported counts or measurements unavailable for that run.

## Locate the files in the project Drive

The paths below are relative to the Drive root used in the Colab guide. Adjust that root in the cells if your copy lives inside a shared folder.

| Drive path | Use |
| --- | --- |
| `images_001/`, `images_001_metadata.csv`, `BBox_List_2017.csv` | Source X-rays, metadata, and box annotations |
| `lung_masks_pilot500/`, `masking-pilot/pilot.csv`, `masking-pilot/run/` | Original 500-image pilot inputs, split, reports, and checkpoints |
| `masking-box-audit/coverage-summary.csv` | Coverage audit summary from Colab |
| `masking-followup/split.csv`, `masking-followup/imagenet-fast/` | Whole-image split, checkpoint, and held-out report for the demo |
| `masking-followup/split-with-masks.csv`, `masking-followup/lung-masks/` | The larger masking split and its masks. Two X-rays with unusable masks were omitted from all seven settings. |
| `masking-followup/margin-sweep/` | Larger masking checkpoints, `config.json`, `validation.json`, and `validation.png` |
| `masking-followup/mask-figures/lung-mask-overlay.png` | Green overlay on a validation X-ray |
| `masking-followup/mask-figures/mask-expansion-comparison.png` | Same X-ray shown whole, with the 0% mask, and with a 10% expansion |

Ask Ahmed for access to the project Drive folders you need. Keep the original X-rays, image-level labels, manifests, masks, and X-ray illustrations in the team's approved storage. Check the dataset terms and fair rules before displaying or distributing X-ray examples. To regenerate the pictures, use the [mask-figure cell](TRAINING_GUIDE.md#make-the-mask-overlay-and-expansion-figures).
