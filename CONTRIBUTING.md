# Contributing

Start with the [research protocol](RESEARCH_PROTOCOL.md) and reproduce the synthetic checks before changing the analysis. Keep model selection, calibration, and final test evaluation separate. Changes to the primary endpoint, data split, or stress conditions should explain their scientific effect.

## Development checks

Install `requirements-core.txt`, run the project's numerical suite, run `node --test docs/tests/*.test.mjs`, and run `python scripts/check_site.py`. The GitHub Actions workflow also runs download-free model tests with CPU PyTorch. The checks do not establish clinical validity.

For website work, serve `docs/` with `python -m http.server 8000 --directory docs` and inspect both a narrow mobile layout and a desktop layout. Keep the interactive examples explicitly synthetic and usable with a keyboard. Use relative local asset paths because the site is hosted under a repository prefix.

## Research data and results

Keep dataset images, DICOM files, identifiers, manifests, checkpoints, and unpublished prediction files out of commits and issues. Dataset access and use remain governed by the original provider's terms; the source-code license does not license the data. Report bugs with small fabricated examples whenever possible.

When adding results, state the exact cohort, exclusions, split, seeds, software versions, checkpoint selection rule, support counts, and uncertainty method. Report all predeclared conditions and unsuccessful results. A synthetic software fixture must never be presented as a patient-data result.
