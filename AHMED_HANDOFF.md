# Ahmed's project handoff

Hi Ahmed! This is the shared science-fair project. Start here to catch up, and ask the assistant to help you through any step.

Send your teammate the [partner handoff](PARTNER_HANDOFF.md) for the results CSVs, code, and project Drive paths.

## What we're studying

We're investigating whether expanding a lung mask around chest X-rays preserves signs of diseases near the lung boundary while reducing a model's sensitivity to background artifacts. The experiment compares seven conditions: 0%, 5%, 10%, 15%, 20%, 25%, and an unmasked baseline. The classifier predicts Pneumonia, Effusion, and Cardiomegaly. See [PROJECT.md](PROJECT.md) for the full research plan and selection rule.

The code trains a separate DenseNet-121 model per condition and selects a margin using validation data. Its shortcut test uses an artificial striped mark. See [PILOT_RESULTS.md](PILOT_RESULTS.md) for the completed real-data experiment and its limitations.

## What's in GitHub

- [README.md](README.md) explains the repository, commands, and change history.
- [notebooks/pilot_colab.ipynb](notebooks/pilot_colab.ipynb) is the existing training notebook. It currently expects a repository copy, NIH images, metadata, and matching masks; it does not download the dataset or generate masks.
- [src/masking/](src/masking/) contains data preparation, training, evaluation, and Grad-CAM.
- [SKILLS.md](SKILLS.md) suggests useful skills and learning resources.

The code has passed three small tests and an end-to-end run with synthetic images. Those are pipeline checks, not science results. The intended initial real-data trial is 500 images, before considering a larger 5,000-image pilot. A 500-image sample may have too few positive cases, particularly for Pneumonia, to support a meaningful comparison.

## Current status

Ahmed mounted Google Drive in Colab and confirmed that `/content/drive/MyDrive/images_001` contains 4,999 unique PNG filenames after the direct Colab archive upload stopped early. The first five PNGs opened successfully. All 4,999 filenames matched the NIH metadata and represent 1,335 patients. Ahmed ran the six-image mask trial and shared three overlays that broadly covered both lung fields. The 500-image mask batch passed the basic file checks with zero failures. All 12 overlays in a random visual spot check broadly covered both lung fields. Ahmed saved a patient-level split with seed 47. Validation and test each have one Pneumonia-positive image, so the results will be treated as a feasibility check. Ahmed reported that the real-data sweep completed successfully. The validation report selected no mask margin. Ahmed completed the held-out evaluation of the unmasked baseline on 76 test X-rays. Across the 4,999 matched images, Ahmed counted 48 Pneumonia-positive patients, 177 Effusion-positive patients, and 93 Cardiomegaly-positive patients. Among 1,001 patients outside the pilot, 15 had Pneumonia, 80 had Effusion, and 59 had Cardiomegaly. Check additional NIH images for new positive patients before planning the larger run. The dated record is in [PROGRESS.md](PROGRESS.md).

## Resume in Colab

1. Mount Google Drive and use `/content/drive/MyDrive/images_001` as the image folder. The team used [NIH ChestX-ray14 on Box](https://nihcc.app.box.com/v/ChestXray-NIHCC) for the images and the [TorchXRayVision NIH metadata copy](https://raw.githubusercontent.com/mlmed/torchxrayvision/master/torchxrayvision/data/Data_Entry_2017_v2020.csv.gz) for the filename check.
2. Generate masks for six reproducibly sampled images using [TorchXRayVision ChestX-Det PSPNet](https://github.com/mlmed/torchxrayvision/blob/master/scripts/segmentation.ipynb). Combine the left and right lung predictions at a probability threshold of 0.5, save binary PNGs at the original dimensions in a separate trial folder, and inspect the overlays.
3. Record the model and weights used, possible overlap with NIH images, and any overlay failures before generating the larger batch.

## Submission and follow-up

- Use [PILOT_RESULTS.md](PILOT_RESULTS.md) for the write-up. The run outputs are in Drive under `masking-pilot/run`, and the fixed seed-47 split is in `masking-pilot/pilot.csv`.
- Use the [single-X-ray Colab demo](TRAINING_GUIDE.md#see-the-scores-for-one-x-ray) to view model scores and dataset labels from the saved checkpoint.
- The [judges' notebook](notebooks/judges_demo.ipynb) loads the selected follow-up checkpoint and displays its scores, dataset labels, and a heatmap for three preselected held-out cases.
- Record the segmentation package version and weights used for reproducibility.
- Follow the [whole-image model comparison](TRAINING_GUIDE.md#improve-the-whole-image-model) to compare a random start with ImageNet initialization plus rare-label weighting. Ahmed saved the fresh 4,999-image split in `masking-followup/split.csv`. It met the positive-patient minimum for all three labels in each group. Both recipes ran on synthetic images. The larger NIH comparison is pending in Colab.
- For a shorter Colab run, use the [faster model cell](TRAINING_GUIDE.md#train-a-faster-model). It reuses the same split and trains the scoring layer on frozen ImageNet features. Ahmed completed this run on NIH images. It reached mean validation average precision of 0.1915, and the per-label scores are in [PROGRESS.md](PROGRESS.md).
- The [fine-tuning cell](TRAINING_GUIDE.md#fine-tune-the-faster-model) starts from that checkpoint and compares one additional training pass on the same validation split. The test group stays held out while choosing the checkpoint. Fine-tuning scored 0.1303 mean validation average precision versus 0.1915 for the starting checkpoint. Epoch 0 was selected. Ahmed evaluated the selected checkpoint in `masking-followup/imagenet-fast` on the 410 held-out X-rays. The [follow-up results](PILOT_RESULTS.md#4999-image-follow-up) are ready to include in the write-up.
- A second fine-tuning run used a smaller learning rate and reached 0.1889 at best. A regularized layer using global features scored 0.1652, and the regional blend scored 0.1900. The 320-pixel model scored 0.1150. The original 160-pixel model scored 0.1915 and remained selected. See the [resolution result](PILOT_RESULTS.md#exploratory-resolution-comparison) for the uncertainty interval.
- The [CheXpert transfer experiment](TRAINING_GUIDE.md#start-from-a-chest-x-ray-checkpoint) reached 0.1290 mean validation AP before adaptation and 0.1225 after 20 epochs. The ImageNet model remains selected. The [validation comparison table](PILOT_RESULTS.md#exploratory-training-comparisons) records the training experiments.
- The [finding distinction experiment](PILOT_RESULTS.md#distinguishing-the-three-findings) chose contrast weight 0 in the training folds. The original checkpoint led the refitted head in overall mean validation AP and all three other-finding ROC-AUC comparisons.
- Ahmed completed the [box-coverage audit](PILOT_RESULTS.md#annotated-box-visibility-audit) in Colab on 13 X-rays. Cardiomegaly box visibility rose from 69.4% with the tight mask to 98.0% with a 10% margin. The full table includes all margins and the small Effusion and Pneumonia groups.
- The [larger masking and stripe experiment](PILOT_RESULTS.md#larger-masking-and-stripe-experiment) trained all seven conditions on 4,151 X-rays. The tight 0% mask was the only margin to pass the validation rule on 436 X-rays with 432 stripe pairs. Pneumonia ranking was weaker with the tight mask. Use the [mask figure command](TRAINING_GUIDE.md#make-the-mask-overlay-and-expansion-figures) for the two illustrations.

If you want a coding assistant to help, ask it to read this file and continue from the current status. Each teammate should commit and push their work so others can see it. GitHub Actions updates the shared [CHANGELOG.md](CHANGELOG.md) after pushes to main. Changes in a Colab session or on a computer are not automatically pushed to GitHub.
