# CT Context Lab

**How much does the neighboring slice matter?**

[Explore the interactive website](https://jack118672.github.io/ct-context-lab/) · [Read the protocol](RESEARCH_PROTOCOL.md) · [Open the notebook](Run_CT_Hemorrhage.ipynb)

[![Research checks](https://github.com/Jack118672/ct-context-lab/actions/workflows/checks.yml/badge.svg)](https://github.com/Jack118672/ct-context-lab/actions/workflows/checks.yml)

A reproducible experiment in intracranial hemorrhage classification from head CT. It compares adjacent-slice context against a parameter-matched repeated-center control, then tests the effect of missing neighbors. An interactive synthetic phantom makes the input construction and HU windows visible.

**Current status:** research software, a frozen study recipe, and a working educational explorer. No patient images, trained weights, or measured model results are included. The website does not run a hemorrhage detector.

## Explore the project

| Resource | What it contains |
| --- | --- |
| [Website and phantom explorer](https://jack118672.github.io/ct-context-lab/) | Slice navigation, three HU windows, model input modes, and seeded missing-neighbor controls |
| [Research protocol](RESEARCH_PROTOCOL.md) | Cohort audit, patient split, DICOM geometry, training recipe, statistics, and limitations |
| [Run_CT_Hemorrhage.ipynb](Run_CT_Hemorrhage.ipynb) | Guided paired-model and missing-neighbor experiments |
| [Validation record](VALIDATION.md) | Completed software checks and remaining real-data validation |
| [Numerical tests](test_ct_pipeline.py) | Geometry, labels, patient separation, masking, metrics, and integrity checks |

## A controlled comparison

| Model | Input | Role |
| --- | --- | --- |
| Single slice | Three windows of the center slice | Secondary conventional reference |
| Repeated center | Three copies of the center triplet: nine channels | Main matched control |
| Adjacent context | Previous, center, and next slice triplets: nine channels | Main experimental model |

The two nine-channel models share the same ResNet18 architecture and parameter count. Their difference is the information in the input. This isolates the context question more clearly than comparing architectures with different capacity.

**Primary outcome:** slice-level average precision for the `any` hemorrhage label. The paired contrast is context AP minus repeated-center AP, with a patient-cluster bootstrap interval. The six labels also receive AUROC, AP, log loss, Brier score, class counts, and calibration-selected operating points.

The missing-neighbor conditions are **0, 0.25, 0.50, and 1.00**. A deterministic case-and-side mask replaces a missing neighbor with the center slice. The audit distinguishes natural fallbacks from additional stress replacements. These are controlled missing-context conditions, not a validated simulation of scanner changes.

## Quick start: software checks

Use Python 3.11 or newer. The numerical tests and website do not need a GPU or medical images.

```bash
git clone https://github.com/Jack118672/ct-context-lab.git
cd ct-context-lab
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-core.txt
python -m unittest -v test_ct_pipeline.py
```

For the neural and DICOM path, install a matching PyTorch/torchvision pair using the [official installer](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_neural_smoke.py
```

The CPU smoke suite uses random-initialized networks and fabricated, uncompressed DICOM inputs. It does not download weights or establish performance on the research dataset. GitHub Actions runs this separately from the fast numerical suite.

## Run with authorized research data

Use the [RSNA challenge access route](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Intracranial-Hemorrhage-Detection-Challenge-2019). Keep data outside the repository, verify that the release supports patient grouping, and read the full protocol before final runs.

```bash
python ct_pipeline.py prepare --labels /path/to/stage_2_train.csv --dicom-root /path/to/dicom --output prepared --max-patients 1500
python ct_pipeline.py train --manifest prepared/manifest.csv --mode repeated --output runs/repeated_17 --seed 17
python ct_pipeline.py train --manifest prepared/manifest.csv --mode context --output runs/context_17 --seed 17
python ct_pipeline.py predict --manifest prepared/manifest.csv --checkpoint runs/context_17/best.pt --split cal --output predictions/context_cal.csv
python ct_pipeline.py predict --manifest prepared/manifest.csv --checkpoint runs/context_17/best.pt --split test --output predictions/context_test.csv
python ct_pipeline.py predict --manifest prepared/manifest.csv --checkpoint runs/repeated_17/best.pt --split test --output predictions/repeated_test.csv
python ct_pipeline.py evaluate --predictions predictions/context_test.csv --calibration-predictions predictions/context_cal.csv --compare-predictions predictions/repeated_test.csv --output results/context_vs_repeated
```

The 1,500-patient option is a pilot starting point, not a power calculation. Freeze the definitive cohort before final testing. The notebook repeats matched experiments with seeds **17, 29, and 43**, preserves the same manifest, evaluates each model's own calibration thresholds, and runs every declared stress level.

## Website development

The site is buildless HTML, CSS, and JavaScript with no external runtime dependencies. The image is a mathematical phantom generated in the browser; it is not a patient scan or a clinically realistic simulator.

```bash
python -m http.server 8000 --directory docs
# Open http://localhost:8000
node --test docs/tests/*.test.mjs
python scripts/check_site.py
```

GitHub Pages publishes `main` → `/docs`. The site uses relative asset paths, supports keyboard controls, and makes no server-side inference calls.

## Repository map

| Path | Purpose |
| --- | --- |
| `ct_pipeline.py` | Audit, prepare, train, predict, evaluate, and deterministic neighbor masking |
| `test_ct_pipeline.py` | Numerical, geometry, split, metric, and provenance tests |
| `test_neural_smoke.py` | CPU neural and fabricated DICOM execution checks |
| `Run_CT_Hemorrhage.ipynb` | Full paired-experiment workflow |
| `docs/` | Static site, phantom explorer, and browser math tests |
| `.github/workflows/checks.yml` | Automated website and research checks |

## Interpretation and limitations

Neighbors come from the same series, ordered using physical DICOM geometry. Missing headers, inconsistent orientations, duplicate slice positions, and large gaps have explicit exclusion or fallback rules. These rules still require inspection on the actual release; they do not perform image registration.

The unit of prediction is a slice. Patient-cluster bootstrapping keeps each sampled patient's slices together, but does not convert the endpoint into patient-level diagnosis or external validation. A threshold chosen to achieve 95% sensitivity on calibration cases does not guarantee that sensitivity on the test set or future patients.

Independent sigmoid outputs may violate the subtype/any hierarchy; this is reported. Study-level aggregation, temperature calibration, reader comparisons, and external-site validation are not implemented. No claims about clinical readiness or a new architecture are made.

## Sources and attribution

- [RSNA Intracranial Hemorrhage Detection Challenge](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Intracranial-Hemorrhage-Detection-Challenge-2019)
- [RSNA dataset card](https://atlas.rsna.org/cards/bd41bbe2-f161-4c19-841c-85d8b645e306)
- [Flanders et al., dataset construction paper](https://doi.org/10.1148/ryai.2020190211)
- [Prior adjacent-slice method](https://arxiv.org/abs/2208.03403)
- [DICOM image plane geometry](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_c.7.6.2.html)
- [pydicom pixel processing](https://pydicom.github.io/pydicom/stable/reference/pixels.processing.html)

Source code and original website content are under the [MIT license](LICENSE). Dataset and third-party software terms remain separate. See [contribution guidance](CONTRIBUTING.md).

Companion project: [Bone Age Reliability](https://github.com/Jack118672/bone-age-reliability).
