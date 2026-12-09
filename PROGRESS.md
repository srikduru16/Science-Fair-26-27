# Team progress

Add a short entry whenever you make meaningful progress, including work done in Colab or research outside GitHub. Include the date, your name if you want, what you did, the outcome, and the next step. Record what actually happened and avoid passwords, private links, and patient information. Commit and push the entry along with any related project changes.

## Progress so far

- The team defined the Medical Masking Paradox research question and planned a 500-image trial followed by a possible 5,000-image pilot.
- The classifier training and evaluation pipeline, Colab notebook, documentation, and Ahmed's handoff were added to the repository. Three tests and a synthetic-data smoke run passed before the first real-data trial.
- A teammate opened a Colab notebook, downloaded NIH's first image archive, and uploaded it to Colab. The upload measured 1,869,010,379 bytes, below the expected 2,008,470,987 bytes, and extraction failed with an EOFError. Ahmed later found a usable image folder on Drive, as recorded below.
- The shared change history was added to GitHub and updates after commits are pushed to the main branch.

## 2026-11-28 · Ahmed

- Set up the Codex cloud environment for CPU development. The three unit tests passed, and a synthetic run verified data preparation, all seven masking conditions, held-out evaluation, and Grad-CAM. The tested install and startup instructions were saved in the environment draft.
- Downloaded NIH's first ChestX-ray14 archive. A direct upload to Colab stopped at 1,652,555,776 bytes, so Ahmed switched to Google Drive and verified the image folder from Colab.
- Found 4,999 unique PNG filenames under `/content/drive/MyDrive/images_001`. The first five opened successfully. All 4,999 filenames matched the NIH metadata, representing 1,335 patients.
- Ahmed ran the six-image TorchXRayVision ChestX-Det PSPNet trial in Colab and shared three overlays. Both lung fields were broadly covered in the three examples shown. This was a visual spot check.
- Ahmed reported that all 500 pilot masks passed the Colab batch's basic file checks with zero failures. A visual spot check of 12 randomly selected overlays showed broad coverage of both lung fields in all 12, with some variation at the edges.
- Ahmed saved the 500-image patient split using seed 47, the first seed to pass after seed 42 left validation without a Pneumonia-positive image. Counts below are positive images, and an image can have multiple labels.

| Split | Images | Patients | Pneumonia | Effusion | Cardiomegaly |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 344 | 233 | 4 | 35 | 11 |
| Validation | 80 | 50 | 1 | 12 | 3 |
| Test | 76 | 51 | 1 | 10 | 4 |

- Keep the seed-47 manifest fixed across all seven conditions. The small positive counts make this a feasibility run. Ahmed reported that the seven-condition real-data sweep exited successfully in Colab. Ahmed shared the validation report for 80 images and 79 artifact pairs.

- No mask margin met the validation targets. The tight mask eliminated the measured shift from the synthetic mark but retained 84.2% of baseline Effusion ROC-AUC and 82.9% of baseline Cardiomegaly ROC-AUC. The 5% margin retained 98.8% and 62.8%, respectively, and reduced the shift by 35.3%. Validation had one Pneumonia-positive image and three Cardiomegaly-positive images.

- Ahmed shared the held-out report for 76 test X-rays and 75 synthetic-mark pairs. Because validation selected no margin, the report scored the unmasked baseline. Test ROC-AUC was 0.187 for Pneumonia, 0.477 for Effusion, and 0.608 for Cardiomegaly. The mean prediction shift from adding the synthetic mark was 0.00488. The test group had one Pneumonia-positive and four Cardiomegaly-positive X-rays.
- Ahmed counted positives across all 4,999 metadata-matched X-rays. Pneumonia had 65 positive X-rays from 48 patients, Effusion had 487 from 177, and Cardiomegaly had 196 from 93. Among the 1,001 patients outside the pilot, 15 had Pneumonia, 80 had Effusion, and 59 had Cardiomegaly. Pneumonia limits the size of a fresh positive test group. Check additional NIH images for new positive patients before generating more masks or training again.

## 2026-11-28 · Team

- Added a plain-language guide explaining the seven classifiers, how validation selects a margin, and how to run the 500-image pilot in Colab after masks are ready.

## 2026-11-30 · Ahmed

- Prepared [PILOT_RESULTS.md](PILOT_RESULTS.md) for the assignment using the completed Colab validation and held-out reports. No mask margin met the pre-set validation targets.
- Added an optional training mode that gives more weight to rare positive labels using training counts. All three existing tests passed. A 60-image synthetic check verified all seven conditions, held-out evaluation, and rejection of attempts to mix weighted and unweighted settings in the same run folder. The weighted model has yet to be evaluated on real X-rays.
- Added a single-X-ray prediction command and Colab demo that reuse the saved pilot checkpoint and show its three scores alongside the dataset labels. The command matched direct checkpoint predictions for both masked and unmasked synthetic samples. The real-data demo will use Ahmed's existing Colab files.
- Added a larger-cohort split planner that reserves fresh patients for validation and test and checks positive patient counts. Added a whole-image classification comparison that runs without lung masks and can fine-tune ImageNet weights with rare-label weighting. Verified split isolation, deterministic planning, both training recipes, and checkpoint reloads on synthetic data. The larger NIH comparison is pending in Colab.

- Ahmed created the follow-up split with seed 42 and saved it as `masking-followup/split.csv`. All three groups met the five-positive-patient minimum for each label. The next step is to train and compare the two whole-image models on this fixed split.

| Follow-up split | X-rays | Patients | Pneumonia-positive patients | Effusion-positive patients | Cardiomegaly-positive patients |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 4,153 | 935 | 37 | 147 | 63 |
| Validation | 436 | 200 | 6 | 18 | 15 |
| Test | 410 | 200 | 5 | 12 | 15 |

- Ahmed reported that the original Colab comparison showed only its launch message after 23 minutes. Added a faster ImageNet option that reuses the full follow-up split and trains the scoring layer on cached features. All five tests passed. A matched three-epoch CPU test on synthetic X-rays took 7.1 seconds for the scoring layer alone and 17.6 seconds for full fine-tuning. The test confirmed that the feature weights and buffers stayed fixed and the trained checkpoint could be scored.

- Ahmed completed the faster whole-image model on Colab CPU. It extracted features from all 4,153 training X-rays and trained the scoring layer for 12 epochs. Training loss fell from 0.5121 to 0.3426. The model reached mean validation average precision of 0.1915 on 436 X-rays.

| Label | Positive validation X-rays | Validation ROC-AUC | Validation average precision |
| --- | ---: | ---: | ---: |
| Pneumonia | 6 | 0.8659 | 0.1005 |
| Effusion | 21 | 0.7769 | 0.2248 |
| Cardiomegaly | 18 | 0.7261 | 0.2492 |

- Added a short fine-tuning option that starts with Ahmed's trained checkpoint and updates the last DenseNet block and scoring layer. It compares checkpoints by mean average precision on the same validation split and keeps the starting checkpoint if its score is highest or tied. All five unit tests passed. A synthetic end-to-end run verified the fallback and checkpoint reload, and a parameter check confirmed that the earlier layers stayed fixed.

- Ahmed completed one fine-tuning epoch on all 4,153 training X-rays in Colab. On the same 436 validation X-rays, mean average precision fell from 0.1915 (starting checkpoint) to 0.1303 (fine-tuned checkpoint). Selection kept epoch 0, the original frozen-feature model.
- Ahmed evaluated the selected whole-image checkpoint on the 410 held-out X-rays and reported ROC-AUC of 0.7802 for Pneumonia, 0.8130 for Effusion, and 0.8257 for Cardiomegaly. Average precision was 0.1542, 0.2646, and 0.3259, respectively, for a mean of 0.2482. The test set contained only five Pneumonia-positive patients. The follow-up measured disease ranking for whole images with zero synthetic-stripe pairs. The results are in [PILOT_RESULTS.md](PILOT_RESULTS.md#4999-image-follow-up).

## 2026-12-01 · Ahmed

- Prepared a one-page science-fair handout and two poster charts using the reported validation and held-out results. The figures show the three masking targets and the whole-image model's held-out ROC-AUC. The files are linked from [PILOT_RESULTS.md](PILOT_RESULTS.md).
- Added a judges' Colab notebook that shows three held-out examples from the chosen checkpoint. It picks each example by dataset label and filename order before seeing model scores. The renderer generated all three cards on synthetic data, and all five tests passed. Rendering the NIH examples requires Ahmed's Drive files.
- Ahmed ran three fine-tuning epochs at learning rate 0.00001 on a Colab T4. Validation mean average precision was 0.1872, 0.1889, and 0.1756. The original checkpoint scored 0.1915 on those same validation X-rays and was retained.
- Added a regularized scoring-layer experiment on the fixed image features. It selects the penalty in three patient-disjoint training folds and compares with the starting checkpoint using validation only. The original held-out report still describes the original model.
- Ahmed completed the regularized global-feature run in Colab. The training folds selected C=0.001 for all three findings. The regularized layer reached 0.1652 mean validation AP compared with 0.1915 for the starting checkpoint, so the original was kept.
- Added a region-aware candidate that pools features from a 2 × 2 grid and blends its prediction with the original model's prediction. The comparison keeps the original when the blend fails to improve mean validation AP.
- Ahmed completed the regional run in Colab. It reached 0.1900 mean validation AP compared with 0.1915 for the starting checkpoint, which remained selected.
- Added a reproducible resolution comparison for 160 × 160 and 320 × 320 inputs. The report compares the same validation patients and computes paired patient-level uncertainty intervals for changes in average precision.

- Ahmed reported that the resolution cell ended with no visible output. Updated the Colab instructions to stream command output, show errors, and print mean AP from the saved comparison file.
- Ahmed recovered the resolution comparison. Mean validation AP was 0.1915 at 160 × 160 and 0.1150 at 320 × 320. The difference was −0.0765, with a paired patient bootstrap 95% interval of [−0.2238, +0.0086]. The 160-pixel model remains selected, with the original held-out report.
- Ahmed ran the CheXpert experiment on NIH images in Colab. Mean validation AP was 0.1290 before adaptation and 0.1153, 0.1129, 0.1168, and 0.1225 at epochs 5, 10, 15, and 20. The CheXpert run retained epoch 0. The original ImageNet model remains the best candidate at 0.1915 on the shared validation split.
- Added an experiment that compares each target finding with images labeled for another finding and fits three independent scores. The contrast weight is chosen within training using patient-disjoint folds. The report records overall validation AP and per-finding AUC against the other findings. Synthetic checks verified folding, overlapping labels, the three comparison scores, and checkpoint loading.
- Ahmed completed the finding distinction experiment. Training folds favored contrast weight 0 (0.1423 mean fold AP). Its refitted scoring layer reached 0.1239 mean validation AP versus 0.1915 for the original. The original also led all three other-finding ROC-AUC comparisons. See [the distinction results](PILOT_RESULTS.md#distinguishing-the-three-findings) for counts and scores.
- Ahmed completed the box-coverage audit on 13 boxes from 13 unique X-rays. Increasing the mask from 0% to 10% raised mean visible box area from 69.4% to 98.0% for Cardiomegaly (9 images), from 81.9% to 99.2% for Pneumonia (3), and from 29.0% to 93.0% for the single Effusion image. The unmasked control gave 100.0% for all three. See the [full coverage table](PILOT_RESULTS.md#annotated-box-visibility-audit).

## 2026-12-03 · Ahmed

- Ahmed identified that the 4,999-image follow-up only measured whole-image disease ranking. Added a workflow to generate masks for that same split, review a deterministic preview, and run the original seven masking conditions and paired stripe test using the stronger ImageNet training recipe. All seven existing tests passed. A smoke run verified official PSPNet segmentation and cached recovery, plus all seven classifiers and matched stripe pairs on synthetic X-rays. The 4,999-image comparison is pending in Colab.
- Ahmed reported that Colab lacked the project checkout when starting mask generation. Updated the setup cell to mount Drive and clone a fresh checkout or update an existing one before running.
- Ahmed's segmentation run checked 4,999 X-rays and reported two empty or full masks. Added an option to save a separate manifest of valid cases, preserving the original patient assignments and requiring both binary outcomes for every finding in each split.
- Ahmed shared the larger sweep report. All seven conditions trained on 4,151 X-rays each. Validation included 436 X-rays and 432 stripe pairs. The tight mask retained 95.6% of the baseline Effusion ROC-AUC, reached 121.9% of baseline Cardiomegaly ROC-AUC, and eliminated the measured stripe shift. It was the only margin that passed. Pneumonia ROC-AUC fell from 0.858 to 0.517.
- Added a Colab command that renders a saved lung mask overlay and a tight-versus-expanded comparison for the same validation X-ray.
- Ahmed reported that the two mask figures were finished in Colab. Prepared a partner handoff with the aggregate results tables, code, and Drive locations for the figures and experiment files.

## 2026-12-08 · Ahmed

- Added a paired patient bootstrap check for the tight-mask result. It uses the saved validation checkpoints to estimate uncertainty in the boundary AUC ratios, stripe suppression, and Pneumonia AUC change. The report includes the fraction of resamples that pass the original rule. The NIH uncertainty results are pending.
- Added a resumable validation stress test comparing the saved unmasked and tight-mask models across stripe locations, stripe intensities, and brightness changes. The NIH results are pending in Colab.
