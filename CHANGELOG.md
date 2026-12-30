# Changelog

## Unreleased

- Documentation site at datasciencedynamics.com/epitext.
- Structured docstrings for every public function, and a quickstart notebook. No changes to the code.

## 0.0.0a2 (2026-12-30)

- Rewrote the README, and added a short one (`README_min.md`) for PyPI.
- Added the DOI and ORCID to the citation file.
- Updated the GitHub Actions used for testing and publishing.
- No changes to the code.

## 0.0.0a1 (2026-12-30)

First alpha release.

- Prevalence with Wilson intervals, and the ratio of keyword rate to definition rate.
- LLM labeling with a codebook: local models through Ollama, or any OpenAI-compatible API. Saves after every text, resumes, and records the model and settings with each label.
- Agreement between raters (Cohen's kappa, Krippendorff's alpha), repeatability of one rater, and accuracy against reference labels.
- Classifier training on LLM labels, calibration checks overall and by group, and corrected prevalence for a full corpus.
- Command line: `compare`, `agree`, `stability`, `label` and `distill`.
- Examples: vasectomy posts on Reddit, and antidepressant reviews with human labels.
