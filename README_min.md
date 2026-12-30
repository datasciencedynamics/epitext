<img src="https://raw.githubusercontent.com/datasciencedynamics/epitext/refs/heads/main/assets/logo.svg" width="220" alt="epitext">

<br>

[![PyPI](https://img.shields.io/pypi/v/epitext.svg?include_prereleases)](https://pypi.org/project/epitext/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25809557.svg)](https://doi.org/10.5281/zenodo.25809557)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/datasciencedynamics/epitext/blob/main/LICENSE)

`epitext` measures how common a clinical outcome is in free text. It applies a written definition with an LLM, tests whether the labels can be trusted, and extends the estimate to a full corpus with a calibrated classifier.

## Prerequisites

- `Python`: version `3.10` or higher

These are installed automatically:

- `numpy`: version `1.22` or higher
- `pandas`: version `1.5` or higher
- `scikit-learn`: version `1.2` or higher
- `typer`: version `0.9` or higher

Labeling with a local model also needs [Ollama](https://ollama.com).

## Installation

```bash
pip install epitext
```

## Quick start

```python
from epitext import kappa, prevalence, prevalence_ratio

prevalence(definition)                  # share of texts that meet the definition
prevalence_ratio(keyword, definition)   # how far off the keyword count is
kappa(rater_a, rater_b)                 # agreement beyond chance
```

Each input is a column of 0s and 1s, one per text.

## Documentation

Labeling with an LLM, accuracy checks, corpus estimates, the command line and validation results are in the [full README on GitHub](https://github.com/datasciencedynamics/epitext#readme).

## Author

Leonid Shpaner, University of San Diego and Data Science Dynamics. [leonshpaner.com](https://www.leonshpaner.com)

## License

`epitext` is distributed under the [MIT License](https://github.com/datasciencedynamics/epitext/blob/main/LICENSE).

## Support

Questions or problems? Please open an [issue on GitHub](https://github.com/datasciencedynamics/epitext/issues).
