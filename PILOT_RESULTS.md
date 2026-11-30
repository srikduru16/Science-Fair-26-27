# The Medical Masking Paradox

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

For a follow-up, add positive patients and reserve a fresh patient-level test group. Of 1,001 patients outside the pilot in the current image folder, 15 had Pneumonia, 80 had Effusion, and 59 had Cardiomegaly. The code also offers an optional training setting that gives rare positive labels more weight. Its ability to run was checked on synthetic data. Its effect on real X-rays remains to be measured in a separate experiment.

*Source for the numerical results: Ahmed's Colab `validation.json` and `heldout.json` for the completed 500-image pilot. See [project design](PROJECT.md) and [team progress](PROGRESS.md) for the protocol and run history.*
