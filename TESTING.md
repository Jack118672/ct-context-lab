# Validation record

Validation date: 28 November 2026.

## Checks completed

The packaged runtime passed **19 synthetic unit and integration tests** using:

```bash
python -m unittest -v test_ct_pipeline.py
```

The tests cover label reshaping, identical and conflicting duplicates, missing labels, HU scaling and window values, aspect-preserving padding, physical slice ordering, series boundaries, large-gap fallback, duplicate-position exclusions, opposing in-plane directions with a shared normal, patient-separated split reproducibility, cross-patient neighbor rejection, threshold calculation with ties, operating-point support and descriptive low-support warnings, explicit absent-class metrics, paired patient-bootstrap behavior, deterministic missing-neighbor masking, natural versus added fallback counts, evaluation output and prediction-integrity verification.

Python compilation passed for both Python modules. The main CLI help command also ran successfully.

## Checks that remain

PyTorch, torchvision and pydicom were not installed in the provided runtime. Therefore this validation did not exercise real DICOM decoding, ImageNet weight downloading, tensor augmentation, neural-network forward/backward passes, GPU training or checkpoint prediction. Run a small real-data pilot after installing those dependencies, inspect a representative set of preprocessed slices, and complete the same prepare/train/predict/evaluate flow before starting the final experiments.

All numerical examples used in the tests are constructed software fixtures. They are not measured patient outcomes, model performance results, or evidence of diagnostic ability. The package contains no medical data or trained model.
