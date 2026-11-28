# Validation record

Verified on 28 November 2026 from the completed GitHub Actions jobs and their logs. The [Research checks workflow](https://github.com/Jack118672/ct-context-lab/actions/workflows/checks.yml) records checks for each published commit.

## Verified published run

The [successful run 46186491273](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273) checked commit [`4207b44ca0fa8f43056cfbaad11842b40ca0d151`](https://github.com/Jack118672/ct-context-lab/commit/4207b44ca0fa8f43056cfbaad11842b40ca0d151). Both jobs completed successfully. These results apply to that commit; later changes require their own passing run.

| Check | Observed result | Evidence |
| --- | --- | --- |
| Python numerical and integration suite | 19 passed, no skips | [Numerical and website job](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273/job/141107524921) |
| CPU neural and synthetic DICOM smoke suite | 3 passed, no skips; 4.650 seconds | [CPU model and input job](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273/job/141107524670) |
| JavaScript demonstration suite | 11 passed, no skips | [Numerical and website job](https://github.com/Jack118672/ct-context-lab/actions/runs/46186491273/job/141107524921) |
| Python compilation | Passed | Numerical and website job |
| Static site and notebook checks | One HTML page, local assets and anchors, and notebook code-cell syntax passed | Numerical and website job |

The CPU job set `REQUIRE_NEURAL_TESTS=1`, so missing neural or DICOM dependencies would have failed the job instead of silently skipping its tests. The three smoke tests exercised a random-initialized model's forward pass, backward pass and optimizer update; checkpoint saving and restoration; matched nine-channel initialization; and fabricated, uncompressed DICOM decoding with HU-window and channel-order checks. They also verified that replacing both neighbors gives the repeated-center input. See [TESTING.md](TESTING.md) for the individual test names.

## Environment recorded in the CPU job

| Component | Observed version |
| --- | --- |
| Operating system | Ubuntu 26.04.1 LTS |
| Python | CPython 3.11.18 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| pydicom | 3.0.2 |
| NumPy | 2.4.6 |
| pandas | 3.1.1 |
| Pillow | 12.3.0 |
| scikit-learn | 1.9.1 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.2 |

These versions come from the setup and `pip freeze` output in the linked CPU job. They describe the environment tested in this run; they are not a guarantee for every dependency combination allowed by the requirements files.

## Historical authoring checks

Before publication, the authoring runtime passed the 19-test numerical suite and Python compilation, but did not have PyTorch, torchvision or pydicom installed. Neural execution and DICOM decoding were therefore untested at that stage. The later GitHub Actions run above adds actual CPU neural execution and synthetic uncompressed DICOM decoding. It does not establish execution on the medical dataset. The notebook itself remains unexecuted, with syntax-checked code cells and no stored execution outputs.

## What these checks do not establish

No real medical dataset has been used to train or evaluate a model for this project. Synthetic fixtures and CPU smoke tests check software behavior only. They do not measure patient-data accuracy, sensitivity, fairness, generalization, or clinical utility. A real-data pilot and the complete frozen research experiment remain necessary.

The CPU tests used random initialization and did not download pretrained weights. ImageNet download and pretrained initialization, GPU execution, full training with augmentation, decoding the actual dataset or compressed DICOM transfer syntaxes, and the complete prepare/train/predict/evaluate workflow remain unverified by this run. No pretrained checkpoint is bundled. Preserve exact package versions and data-release checksums when those checks are completed in the study environment.
