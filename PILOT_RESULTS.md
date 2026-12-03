# The Medical Masking Paradox

[One-page results handout](presentation/science-fair-results.pdf) · [Masking pilot chart](presentation/mask-validation.png) · [Held-out ROC-AUC chart](presentation/heldout-roc-auc.png)

[Judges' Colab demo](notebooks/judges_demo.ipynb) shows three held-out examples from the saved model.

## 500-image science-fair results

**Research question.** How much space can we add around a lung mask so an X-ray classifier retains disease information while staying insensitive to a synthetic background stripe?

**Hypothesis.** A 10–15% expansion might preserve disease scores and block most of the stripe's effect.

**Result.** None of the six tested masks met both goals in this pilot. The tight mask removed the measured effect of the stripe, while its disease scores fell below the targets. The 5% expansion preserved the Effusion score, while its Cardiomegaly score and stripe suppression fell short.

## Method

We used 500 X-rays from NIH ChestX-ray14 with matching lung masks generated using TorchXRayVision ChestX-Det PSPNet. A visual spot check of 12 masks showed broad coverage of both lung fields. We kept all images from each patient in the same split and used the same split (seed 47) for all seven DenseNet-121 models. Each model saw a different amount of the image, from the tight mask (0%) to the full X-ray. Positive counts are for X-rays, and an X-ray can have multiple labels.

| Split | X-rays | Patients | Pneumonia positives | Effusion positives | Cardiomegaly positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 344 | 233 | 4 | 35 | 11 |
| Validation | 80 | 50 | 1 | 12 | 3 |
| Held-out test | 76 | 51 | 1 | 10 | 4 |

The selection rule required each candidate to retain at least **95%** of the unmasked ROC-AUC for **both** Effusion and Cardiomegaly and reduce the mean prediction shift from the stripe by at least **90%**. ROC-AUC measures how well the model ranks positive images above negative ones. We measured the stripe effect by comparing predictions on the same image with and without the stripe.

## Validation results

The validation report scored 80 X-rays and included 79 paired stripe comparisons. The final column gives the change in the model's predicted probability in percentage points, averaged across labels and image pairs. Smaller values indicate less reaction to the stripe.

| Condition | Pneumonia ROC-AUC | Effusion ROC-AUC | Cardiomegaly ROC-AUC | Mean stripe effect (percentage points) |
| --- | ---: | ---: | ---: | ---: |
| Unmasked | 0.000 | 0.690 | 0.558 | 0.469 |
| 0% | 0.873 | 0.581 | 0.463 | 0.000 |
| 5% | 0.316 | 0.681 | 0.351 | 0.303 |
| 10% | 0.671 | 0.438 | 0.251 | 2.946 |
| 15% | 0.380 | 0.446 | 0.290 | 0.554 |
| 20% | 0.785 | 0.365 | 0.225 | 1.327 |
| 25% | 0.975 | 0.309 | 0.143 | 2.318 |

- **0% mask:** Removed 100% of the measured stripe effect. It retained 84.2% of the baseline Effusion score and 82.9% of the baseline Cardiomegaly score.
- **5% mask:** Kept 98.8% of the baseline Effusion score and 62.8% of the Cardiomegaly score. It reduced the measured stripe effect by 35.3%.
- The 25% condition's Pneumonia ROC-AUC came from ranking a single positive X-ray against 79 negative X-rays. That one case gives little evidence about future Pneumonia performance.

## Held-out results

The selection rule chose no margin, so the held-out report scored the unmasked model on 76 X-rays. Its average prediction shift over 75 stripe pairs was 0.488 percentage points.

| Condition | ROC-AUC | Average precision |
| --- | ---: | ---: |
| Pneumonia | 0.187 | 0.016 |
| Effusion | 0.477 | 0.241 |
| Cardiomegaly | 0.608 | 0.124 |

## What we can conclude

The pilot demonstrated a trade-off in this sample. The tight mask successfully blocked the test stripe, and none of the tested margins preserved both disease scores while also blocking enough of the stripe's effect. The held-out baseline's modest scores and the small number of positive cases limit how far we can generalize. The stripe represents one artificial background cue. The experiment uses report-derived labels and serves as a research benchmark.

## Annotated box visibility audit

We matched 13 NIH bounding boxes to 13 available X-rays, generated lung masks with ChestX-Det PSPNet, and measured the percentage of each annotated box visible at the original pilot's mask margins. Each column is the mean percentage across the X-rays with that finding, rounded to one decimal place.

| Mask margin | Cardiomegaly (9 X-rays) | Effusion (1 X-ray) | Pneumonia (3 X-rays) |
| --- | ---: | ---: | ---: |
| 0% | 69.4% | 29.0% | 81.9% |
| 5% | 88.3% | 64.1% | 95.6% |
| 10% | 98.0% | 93.0% | 99.2% |
| 15% | 99.8% | 100.0% | 99.9% |
| 20% | 100.0% | 100.0% | 100.0% |
| 25% | 100.0% | 100.0% | 100.0% |
| Unmasked | 100.0% | 100.0% | 100.0% |

For Cardiomegaly, a 10% margin kept **28.6 percentage points** more of the annotated boxes visible than the tight mask. This supports the possibility that tight masking can remove parts of regions relevant to the task. The audit measures box visibility on a small sample. The 500-image classification experiment provides the evidence about model scores. The Effusion value describes one X-ray.

## 4,999-image follow-up

We tested whether a whole-image model trained on a larger sample could rank the three findings on fresh patients. We used 4,153 training X-rays, 436 validation X-rays, and 410 held-out X-rays. Patients from the original pilot were eligible only for training in the follow-up. The model used fixed ImageNet DenseNet-121 features and trained a scoring layer that gave more weight to rare positive examples.

On the same validation split, the original scoring-layer model reached **0.1915 mean average precision**. One pass of fine-tuning the last DenseNet block reached **0.1303**, so we kept the original model and scored it on the held-out group.

| Finding | Positive test X-rays | Positive test patients | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Pneumonia | 7 | 5 | 0.780 | 0.154 |
| Effusion | 15 | 12 | 0.813 | 0.265 |
| Cardiomegaly | 23 | 15 | 0.826 | 0.326 |

The three findings averaged **0.248 average precision** on the held-out group. The scores describe how the model ranked cases. The small positive counts, especially five Pneumonia-positive patients, limit how precisely we can estimate performance. The follow-up tested whole-image disease ranking. It used a different patient split from the original pilot, so the two sets of test scores are descriptive. The mask and stripe conclusions come from the 500-image experiment.

### Exploratory training comparisons

The table compares training changes on the same 436 validation X-rays. The values for each candidate exclude the original checkpoint, which the code kept whenever it scored higher. The repeated comparisons use the same validation split.

| Model or training change | Mean validation AP |
| --- | ---: |
| Original 160 × 160 ImageNet features with a trained scoring layer | **0.1915** |
| One epoch of last-block fine-tuning at learning rate 0.0001 | 0.1303 |
| Three epochs of last-block fine-tuning at learning rate 0.00001, best epoch | 0.1889 |
| Regularized scoring layer on whole-image features | 0.1652 |
| Original model blended with region-aware scores | 0.1900 |
| 320 × 320 inputs | 0.1150 |
| CheXpert features with the original CheXpert scoring layer | 0.1290 |
| CheXpert features with a scoring layer adapted on NIH X-rays, best evaluated epoch | 0.1225 |
| New scoring layer chosen by patient-grouped folds (contrast weight 0) | 0.1239 |

The original model remained the best observed candidate on this validation sample. A larger independent group of positive patients would give a more reliable test of future training changes.

### Distinguishing the three findings

We tried adding a training penalty for ranking a case with another finding above a case with the target finding. Three patient-separated training folds favored weight 0 for the additional penalty. The new scoring layer reached 0.1239 mean validation AP, and we kept the original at 0.1915.

We also compared each target's positive images with validation images labeled for another finding and without the target label. These comparisons use only X-rays with at least one of the three recorded findings.

| Target | Positive images | Images with other findings and no target label | Original ROC-AUC | New scoring layer ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Pneumonia | 6 | 34 | 0.809 | 0.716 |
| Effusion | 21 | 19 | 0.637 | 0.599 |
| Cardiomegaly | 18 | 22 | 0.679 | 0.601 |

The original model ranked cases above chance for all three comparisons on this sample. The small groups and report-derived labels limit what we can infer about how reliably it distinguishes the findings on new patients.

### Exploratory resolution comparison

With the same training settings and patient split, the 160 × 160 input scored **0.1915** mean validation average precision and the 320 × 320 input scored **0.1150**. The higher-resolution score was **0.0765 lower**, with a paired patient bootstrap 95% interval of **[−0.2238, +0.0086]** for the change. The observed result favored 160 × 160, and the interval includes zero. We kept the 160 × 160 model and its original held-out results.

## Larger masking and stripe experiment

The sweep compared all seven conditions on the same 436 validation X-rays and 432 eligible stripe pairs. Each model used the same 4,151 training X-rays after the two unusable masks were excluded. The selection rule required at least 95% of the unmasked ROC-AUC for Effusion and Cardiomegaly separately and at least a 90% reduction in mean prediction shift from the synthetic stripe.

| Mask margin | Pneumonia ROC-AUC | Effusion ROC-AUC | Cardiomegaly ROC-AUC | Mean stripe effect (percentage points) | Met targets |
| --- | ---: | ---: | ---: | ---: | --- |
| 0% | 0.517 | 0.744 | 0.886 | 0.000 | Yes |
| 5% | 0.419 | 0.752 | 0.855 | 1.596 | No |
| 10% | 0.444 | 0.761 | 0.861 | 1.982 | No |
| 15% | 0.660 | 0.784 | 0.855 | 2.113 | No |
| 20% | 0.698 | 0.776 | 0.821 | 1.967 | No |
| 25% | 0.795 | 0.767 | 0.765 | 2.025 | No |
| Unmasked | 0.858 | 0.779 | 0.727 | 2.694 | Baseline |

The 0% mask was the only condition that passed. It retained **95.6% of the unmasked Effusion ROC-AUC**, reached **121.9% of the unmasked Cardiomegaly ROC-AUC**, and eliminated the measured prediction shift from this stripe. Its Pneumonia ROC-AUC fell from **0.858 to 0.517**. Pneumonia was outside the selection rule and had six positive images in validation. These scores describe performance on the validation split used to choose the margin. The previous 410-image report covers the whole-image model, and an independent evaluation of the tight mask remains to be done.

The [mask figure command](TRAINING_GUIDE.md#make-the-mask-overlay-and-expansion-figures) illustrates how the saved lung mask and an example expansion were applied.

Numerical results come from Ahmed's Colab validation, held-out, and coverage reports. [Project design](PROJECT.md) and [team progress](PROGRESS.md)
