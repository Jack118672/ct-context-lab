# Test execution record

Verified on 28 November 2026. The [successful Research checks run 46186491273](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273) tested commit [`4207b44ca0fa8f43056cfbaad11842b40ca0d151`](https://github.com/Jack118672/ct-context-lab/commit/4207b44ca0fa8f43056cfbaad11842b40ca0d151). This record is based on the completed jobs and their logs, not the presence of a workflow file.

## Numerical and website job

The [numerical and website job 141107524921](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273/job/141107524921) passed **19 Python unit and integration tests**, with no skips, using:

```bash
python -m unittest -v test_ct_pipeline.py
```

The tests cover label reshaping, identical and conflicting duplicates, missing labels, HU scaling and window values, aspect-preserving padding, physical slice ordering, series boundaries, large-gap fallback, duplicate-position exclusions, opposing in-plane directions with a shared normal, patient-separated split reproducibility, cross-patient neighbor rejection, threshold calculation with ties, operating-point support and descriptive low-support warnings, explicit absent-class metrics, paired patient-bootstrap behavior, deterministic missing-neighbor masking, natural versus added fallback counts, evaluation output and prediction-integrity verification.

The same job passed **11 JavaScript demonstration tests**, with no skips, using `node --test docs/tests/*.test.mjs`. These check window endpoints, invalid arguments, Python-compatible SHA masking, deterministic nested masks, geometric boundary fallbacks, added replacement counts, channel order, the synthetic phantom, and download provenance.

`python -m compileall -q .` passed. `python scripts/check_site.py` passed for one HTML page, local assets and anchors, and notebook code-cell syntax. These static checks do not execute the research notebook or replace visual browser review.

## CPU neural and synthetic DICOM job

The [CPU model and input job 141107524670](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273/job/141107524670) executed:

```bash
REQUIRE_NEURAL_TESTS=1 python -m unittest -v test_neural_smoke.py
```

All **3 tests passed**, with no skips, in **4.650 seconds**:

1. `test_cpu_optimizer_step_and_checkpoint_roundtrip` exercised a random-initialized nine-channel ResNet18 on synthetic 64-pixel tensors: six output logits, finite binary cross-entropy loss and gradients, an optimizer update, sigmoid probabilities, and a checkpoint save/load roundtrip with identical evaluation predictions.
2. `test_expanded_initialization_preserves_repeated_input_response` checked the repeated and context models' identical initial state and parameter count, the repeated-and-divided first-convolution weights, and the matching first-convolution response to a repeated center triplet.
3. `test_uncompressed_dicom_decoding_and_nine_channel_inputs` wrote and decoded fabricated DICOM files, checked the HU window values, constructed physically ordered neighbor inputs, verified label/channel order, and confirmed that 100% neighbor replacement matches the repeated-center input.

The job set `REQUIRE_NEURAL_TESTS=1`; a missing torch, torchvision or pydicom installation would fail collection. The models were initialized without pretrained downloads. The fixtures contain no patient data.

The logs record **CPython 3.11.18**, **PyTorch 2.15.0+cpu**, **torchvision 0.29.2+cpu**, and **pydicom 3.0.2** on Ubuntu 26.04.1 LTS. Exact numerical-package versions from the job's `pip freeze` output are listed in [VALIDATION.md](VALIDATION.md).

## Historical authoring record

The original authoring runtime passed the 19-test numerical suite, Python compilation and CLI help, but did not have PyTorch, torchvision or pydicom installed. Its record of untested neural and DICOM execution described that earlier environment. The later CI evidence above verifies CPU neural execution and synthetic uncompressed DICOM decoding for the published commit.

## Checks that remain

The successful smoke job does not verify ImageNet weight downloads or pretrained initialization, GPU training, the complete augmentation/training loop, decoding real dataset files or compressed DICOM transfer syntaxes, full CLI prediction, or end-to-end notebook execution. Run a small real-data pilot, inspect representative preprocessed slices, and complete the prepare/train/predict/evaluate flow before starting the definitive experiments.

No real medical dataset has been used to train or evaluate this project. All numerical examples and neural inputs in these tests are constructed software fixtures. Their passing results are not measured patient outcomes, medical-model performance, or evidence of diagnostic ability. The package contains no medical data or trained model.
