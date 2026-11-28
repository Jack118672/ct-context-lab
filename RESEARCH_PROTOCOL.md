# CT hemorrhage research project

## Research question

Does information from adjacent CT slices improve slice-level intracranial hemorrhage classification compared with a parameter-matched model that sees only the current slice, and how does that improvement change when neighboring slices are unavailable?

The primary contrast is **context versus repeated-center**. Both have nine input channels and the same ResNet18 architecture. Each slice contributes three fixed HU windows. The repeated-center control receives three copies of the current slice; the context model receives previous, current and next slices from the same series. A conventional three-channel single-slice model is a useful secondary reference. Adjacent-slice methods already exist; this project contributes a controlled replication and a predeclared missing-neighbor analysis. It does not claim a new architecture.

This package contains research software and a protocol. It contains no patient images, trained weights or measured clinical results. Its outputs are slice-level research predictions and are not intended for diagnosis or patient care.

## What is implemented

- Strict six-label reshaping: identical duplicate rows are removed; conflicting, missing, nonbinary and logically inconsistent labels stop preparation.
- Header auditing, CT HU conversion, three windows, aspect-preserving square padding and resize.
- Geometric slice ordering within a series using image position projected onto the orientation normal. File names are not used to order slices.
- Whole-series exclusion for conflicting patient/study identity, inconsistent slice-normal, row or column directions, or duplicate positions. All six image-orientation values are retained; no image registration is performed. Missing header rows are logged and excluded. Series boundaries and detected large gaps use center replication.
- One frozen patient-separated train/validation/calibration/test split, approximately 65/15/10/10. Any-bleed patient labels are used for stratification; all subtype counts are reported.
- ResNet18 training with six sigmoid outputs and unweighted binary cross-entropy; validation-only model selection and early stopping.
- Test-only missing-neighbor stress at a chosen probability, deterministic by case and side. Use 0, 0.25, 0.5 and 1.0, declared before testing.
- Immutable prediction CSVs and hashes; held-out metrics for all six labels; constant training-prevalence baselines; calibration-only threshold selection.
- Patient-cluster percentile bootstrap for slice-level any-bleed average precision and the paired difference between models.

## Environment and first checks

Use Python 3.11 or newer. Install a compatible PyTorch/torchvision pair for your GPU using the official PyTorch installer, then install the remaining requirements. The requirements file specifies acceptable ranges; each run saves the exact installed versions. Save `pip freeze` with the experiment when you establish your working environment.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_ct_pipeline.py
python ct_pipeline.py --help
```

The initial authoring environment lacked PyTorch, torchvision and pydicom, so it supported numerical tests and compilation only. Subsequent [GitHub Actions run 46186491273](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273), on 28 November 2026 at commit `4207b44ca0fa8f43056cfbaad11842b40ca0d151`, passed all 19 numerical tests, all 3 CPU neural/synthetic DICOM smoke tests, and all 11 JavaScript demonstration tests. The CPU tests exercised forward/backward computation, an optimizer update, checkpoint restoration, nine-channel input construction, and fabricated uncompressed DICOM decoding without pretrained downloads. See [VALIDATION.md](VALIDATION.md) for job links and exact versions. Real medical-data training and evaluation, GPU execution, pretrained initialization and the complete notebook/CLI workflow remain unverified. Complete a real-data pilot before interpreting research predictions; no synthetic test number is a medical result.

## Data and access

Obtain the RSNA Intracranial Hemorrhage Detection data from the official RSNA/Kaggle route, accept its current terms yourself, and keep the downloaded data outside a public repository. Use the labeled training images to create this study's own held-out partitions. The original competition test set does not provide ordinary public training labels and is not used here.

Expected inputs are a long CSV such as `stage_2_train.csv` with `ID,Label` and the matching `.dcm` images. The parser expects these label suffixes, in this exact order:

`any, epidural, intraparenchymal, intraventricular, subarachnoid, subdural`

Do not replace missing DICOM patient IDs with image IDs. If a data release cannot support patient grouping, this pipeline should stop rather than produce a misleading split. The ID field is treated as the dataset's patient grouping identifier; independently verify its meaning in the release you use.

## Prepare one frozen cohort

Begin with a patient subset to debug the workflow. A 1,500-patient subset is an engineering starting point, not a sample-size guarantee. Inspect the audit: rare subtypes may need a larger cohort. Use all eligible slices of selected patients; do not choose images because a model finds them easy.

```bash
python ct_pipeline.py prepare \
  --labels /your/data/stage_2_train.csv \
  --dicom-root /your/data/stage_2_train \
  --output prepared_pilot --max-patients 1500 --seed 2026
```

Omit `--max-patients` when preparing the definitive cohort. Do this **before** final training and testing. A different cohort is a different experiment: do not repeatedly grow or alter a final cohort after inspecting its test outcomes.

Outputs are `manifest.csv`, `exclusions.csv` and `audit.json`. Review exclusions and positive counts in every partition. The script reads all available headers before selecting a patient subset, so the first audit can still take time. A missing pixel decoder or corrupted pixel array stops training instead of silently changing the cohort.

The geometry rule replicates the center if a neighbor exceeds either the local spacing allowance or the absolute limit: the actual limit is `min(10 mm, 1.5 × series median gap)`. The thresholds are engineering rules, not clinical standards. Predeclare them and inspect representative series. Irregular acquisition geometry and in-plane misregistration are residual limitations. No examination-level completeness or external-site validation is claimed.

## Train the controlled comparisons

Use the same manifest, image size, optimizer, seed, epoch limit and patience across modes. The most informative comparison is `repeated` versus `context`; their parameter counts match. Defaults are 224 pixels, batch 16, AdamW with learning rate 0.0001 and weight decay 0.0001, 15 epochs and patience 5. These are starting settings. Any changes must be decided using training and validation data before opening the final test results.

```bash
python ct_pipeline.py train --manifest prepared_pilot/manifest.csv \
  --mode single --output runs/single_17 --seed 17
python ct_pipeline.py train --manifest prepared_pilot/manifest.csv \
  --mode repeated --output runs/repeated_17 --seed 17
python ct_pipeline.py train --manifest prepared_pilot/manifest.csv \
  --mode context --output runs/context_17 --seed 17
```

Repeat the controlled comparison using seeds 29 and 43 for the prespecified final runs. Keep the prepared data split fixed. Report each seed and their spread; do not present three seeds as three independent patient datasets. Start with seed 17 while debugging, then run the locked final recipe.

Pretrained ImageNet weights download automatically. Use `--random-init` for an offline software smoke test, and clearly label that run as a different initialization. The normalization constants are fixed ImageNet values applied to each three-window group; no validation or test statistics are estimated. The constant-classifier baseline uses training prevalences only. No class weighting or probability recalibration is applied.

If GPU memory is insufficient, lower the batch size identically across comparisons. The implementation uses zero data-loader workers for portability and straightforward reproducibility. It decodes DICOM files on demand and caches a small number of images; this is readable research code, not a high-throughput production loader. Cropping to 224 pixels can miss small abnormalities, so a predeclared 384-pixel sensitivity analysis is a possible later extension, not an implemented result.

## Predict calibration and test sets

First freeze the complete recipe, primary comparison and stress levels in your research log. Fit decision thresholds only on the calibration partition. Predictions are saved to fresh paths and cannot overwrite existing files.

```bash
python ct_pipeline.py predict --manifest prepared_pilot/manifest.csv \
  --checkpoint runs/context_17/best.pt --split cal --output predictions/context_cal.csv
python ct_pipeline.py predict --manifest prepared_pilot/manifest.csv \
  --checkpoint runs/context_17/best.pt --split test --output predictions/context_test.csv
python ct_pipeline.py predict --manifest prepared_pilot/manifest.csv \
  --checkpoint runs/repeated_17/best.pt --split cal --output predictions/repeated_cal.csv
python ct_pipeline.py predict --manifest prepared_pilot/manifest.csv \
  --checkpoint runs/repeated_17/best.pt --split test --output predictions/repeated_test.csv
```

The CSV sidecar records model, manifest and prediction-file hashes. Do not move the DICOM files after freezing the manifest; absolute input paths are part of that manifest. The safeguards refuse accidental prediction-file replacement and detect changes to the manifest or saved predictions. Raw DICOM bytes are not individually hashed, so changing an image at the same path is not detected by these checks. Preserve the original downloaded dataset and record its release or archive checksum separately. Disciplined test isolation remains a researcher responsibility.

## Primary analysis

```bash
python ct_pipeline.py evaluate \
  --predictions predictions/context_test.csv \
  --calibration-predictions predictions/context_cal.csv \
  --compare-predictions predictions/repeated_test.csv \
  --output results/context_vs_repeated --bootstrap 2000
```

The primary measure is **slice-level any-bleed average precision**, reported with prevalence and a 95% patient-cluster bootstrap interval. The comparison interval is for context AP minus repeated-center AP on the same cases. A positive interval supports a benefit on this held-out internal cohort. An interval crossing zero leaves the direction uncertain. These intervals are conditional on a fitted model; they do not capture all uncertainty from training or new hospitals.

For each label, report AUROC, average precision, log loss and Brier score. If a partition contains only one class, ranking metrics are recorded as undefined, rather than hidden behind a favorable number. The program also reports how often the independent outputs violate the logical probability hierarchy; it does not force the any-bleed output above each subtype after testing.

The threshold is the largest observed positive-case score that permits no more than the allowed number of false negatives at the chosen calibration sensitivity target (default 95%, with ties counted as positive). Report the actual calibration and test sensitivity, specificity and PPV, together with their total, positive and negative case counts. Each operating point includes these support counts and a descriptive warning when either class has fewer than 30 cases; this cutoff is not a formal sample-size adequacy rule. A 95% calibration target is not a clinical safety claim and does not guarantee 95% sensitivity on new cases. This is threshold fitting, not full probability calibration.

## Exploratory missing-neighbor analysis

```bash
python ct_pipeline.py predict --manifest prepared_pilot/manifest.csv \
  --checkpoint runs/context_17/best.pt --split test \
  --missing-neighbor-prob 0.25 --output predictions/context_missing25.csv
python ct_pipeline.py evaluate \
  --predictions predictions/context_missing25.csv \
  --calibration-predictions predictions/context_cal.csv \
  --compare-predictions predictions/context_test.csv \
  --output results/missing25_vs_clean
```

Run the same commands for 0.5 and 1.0. Use the same `--stress-seed` throughout (default 3107), so masking is nested across probabilities. The probability applies independently to each neighbor triplet. Missing neighbors are replaced with the center triplet. Each prediction sidecar counts naturally replicated neighbor positions, additional replacements of originally valid neighbors, and the actual final fallback rate. Report these observed counts alongside the requested stress probability. The fallback rate is marked not applicable for models that do not use adjacent context. These synthetic missingness tests are not validation on low-dose scans, scanner changes or another hospital. Keep calibration on clean images, then report the observed degradation. Do not select the best-looking stress level after testing.

## Suggested final figures and claim limits

Make a cohort flow diagram from the exclusion audit; show all subtype prevalences by partition; plot the primary paired AP differences with intervals; add precision-recall curves and performance across missing-neighbor levels. Plotting is a planned reporting step, not a generated result in this package. Review false negatives privately with a qualified mentor; do not treat a heatmap as proof that a model used the right anatomy.

Study-level aggregation, external validation, probability-temperature calibration, human-reader comparisons, formal power calculations and saliency maps are **not implemented**. Those are separate extensions requiring their own validation. Do not compare this subset's numbers directly with published challenge winners unless cohort, split and metric are identical.

## Primary sources and API references

1. RSNA dataset card and access route: https://atlas.rsna.org/cards/bd41bbe2-f161-4c19-841c-85d8b645e306
2. Flanders et al., *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge*: https://doi.org/10.1148/ryai.2020190211
3. Official challenge: https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection
4. Prior context-method example: https://arxiv.org/abs/2208.03403
5. Torchvision ResNet documentation: https://docs.pytorch.org/vision/main/models/resnet.html
6. pydicom pixel processing: https://pydicom.github.io/pydicom/stable/reference/pixels.processing.html
7. scikit-learn average precision definition: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

The local linear HU windowing function is an explicitly defined image preprocessing choice. It is not a complete DICOM diagnostic viewer or an exact implementation of every DICOM display windowing option.
