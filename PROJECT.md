# The Medical Masking Paradox

**Research question.** How much should a lung mask expand to preserve X-ray classification performance for boundary conditions while keeping the classifier insensitive to an artificial background mark?

A tight lung mask can remove useful evidence near the edge of the lungs along with irrelevant features. We will vary the margin, retrain the same architecture at each setting, and measure both effects. This is a research prototype for retrospective benchmarking.

## Pilot design

- **Data.** Sample 5,000 eligible NIH ChestX-ray14 images with a fixed seed. Split by patient into roughly 70% training, 15% validation, and 15% held-out test by patient count. Every condition uses the same manifest. Labels are multi-label metadata derived from reports, so a single image can have several findings.
- **Conditions.** Compare a strict mask (0%), five margins (5%, 10%, 15%, 20%, and 25%), and an unmasked baseline. The margin is a radius in pixels equal to the chosen percentage of the original mask's bounding-box width after resizing. Dilation uses Euclidean distance. Images stay in place and pixels outside the selected mask are set to zero.
- **Controls.** Use a separate grayscale DenseNet-121 for each condition, with the same initialization seed, training order, optimizer, epoch count, and 224 × 224 input. The first pilot uses random initialization. Record the actual run settings and software versions for any result you want to reproduce.
- **Classification.** Report ROC-AUC and average precision separately for Effusion, Cardiomegaly, and Pneumonia. Effusion and Cardiomegaly are the boundary endpoints. Pneumonia is a comparison label. Note the positive counts and label prevalence alongside the metrics.
- **Shortcut check.** Insert a high-contrast striped mark beside the original mask in the lower part of each eligible image, before applying the condition's mask. Evaluate the same image with and without the mark. Measure the mean absolute change in predicted probabilities over eligible images and the three labels. The report includes the number of eligible pairs. Grad-CAM provides qualitative illustrations. This stress test measures sensitivity to the specific synthetic mark. Other cues, including real text, cables, and acquisition differences, need their own audits.
- **Selection.** On validation, choose the smallest tested margin that reaches at least 95% of the unmasked ROC-AUC for **each** boundary label and reduces the mean probability shift by at least 90% relative to unmasked. If the baseline shift is under 0.001, the relative reduction is inconclusive. If no condition qualifies, record that outcome. Use the held-out test only after choosing the margin and freezing the run.
- **Hypothesis.** A 10–15% margin may meet both validation targets. A result outside that range, or no qualifying margin, still answers the pilot question.

## From pilot to poster

Save the manifest and run configuration, condition-by-condition results, and the validation trade-off graph. Pick any example images using a rule you can describe before viewing the heatmaps. Show actual failures, positive counts, and how the held-out result compares with the validation result. A stronger follow-up would report patient-level uncertainty intervals, repeat training across seeds, and evaluate independently annotated real artifacts; these checks are beyond the initial pilot. Small per-label counts, uncertain dataset labels, segmentation mistakes, and a weak unmasked baseline can limit what the pilot establishes.
