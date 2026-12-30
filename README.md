<p align="left">
  <img src="https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg" alt="Data Science Dynamics" width="250"/>
</p>
<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>epitext</h1>
      <p>A Python library for measuring how common a clinical outcome is in free text. It applies a written definition with an LLM, tests whether the LLM's labels can be trusted, and extends the estimate to a full corpus with a calibrated classifier.</p>
    </td>
    <td valign="middle" width="200" align="center">
      <img src="https://raw.githubusercontent.com/datasciencedynamics/epitext/refs/heads/main/assets/logo.svg" alt="epitext" width="200"/>
    </td>
  </tr>
</table>

[![PyPI](https://img.shields.io/pypi/v/epitext.svg?include_prereleases)](https://pypi.org/project/epitext/)
[![Docs](https://img.shields.io/badge/docs-datasciencedynamics.com%2Fepitext-1F6FB2)](https://datasciencedynamics.com/epitext/)
[![Tests](https://github.com/datasciencedynamics/epitext/actions/workflows/tests.yml/badge.svg)](https://github.com/datasciencedynamics/epitext/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25809557.svg)](https://doi.org/10.5281/zenodo.25809557)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Studies of online posts and clinical notes often count keywords and report the share as a prevalence. That measures who used a word, which can be far from who has the condition. In a random sample of 691 posts from r/Vasectomy, 48.6% contain a pain word, but 4.6% describe chronic pain under a clinical definition.

`epitext` covers the four steps needed to replace the keyword count:

- **Compare** a keyword rule with a written definition on the same random sample: prevalence with Wilson intervals, and the ratio of the two rates with a bootstrap interval.
- **Label** texts with an LLM that follows your codebook, using a local model through [Ollama](https://ollama.com) or any OpenAI-compatible API. The model and settings are saved with every label.
- **Check** the labels: agreement between raters, repeatability of one rater, and accuracy against labels made by people.
- **Scale up** with a classifier trained on the labels, calibration checks overall and by group, and a full-corpus prevalence corrected for the classifier's error.

> **For research use.** `epitext` estimates how common something is in a set of texts. It is not a medical device and should not be used to diagnose or make decisions about individual people.

## Installation

```bash
pip install epitext
```

Requires Python 3.10+, numpy 1.22+, pandas 1.5+, scikit-learn 1.2+ and typer 0.9+. Labeling with a local model also needs Ollama and a model, for example `ollama pull qwen3.5:9b`. Full documentation: [datasciencedynamics.com/epitext](https://datasciencedynamics.com/epitext/).

## Usage

The examples below use the label file in this repository, so they run from a clone without a model or an API key.

```python
import pandas as pd

df = pd.read_csv("tests/fixtures/labels.csv")
vas = df[(df["stratum"] == "random") & (df["subreddit"] == "Vasectomy")]
```

### Keyword rate against definition rate

```python
from epitext import prevalence, prevalence_ratio

prevalence(vas["pvps_a"])
# rate 0.046, 95% CI 0.033 to 0.065, 32 of 691

prevalence_ratio(vas["kw_pain"], vas["pvps_a"])
# ratio 10.5, 95% CI 7.8 to 15.3
```

The bootstrap resamples whole texts, so each text's keyword flag and label stay together.

### Label texts with an LLM

```python
from epitext import OllamaRater, label_texts

labels = label_texts(
    texts,                                   # DataFrame with "id" and "text"
    OllamaRater("qwen3.5:9b"),               # temperature 0 by default
    codebook=open("codebook.md").read(),     # your written definition
    fields={"pvps": [0, 1]},                 # labels and their allowed values
    output_file="labels.csv",
)
```

Labels are saved one at a time, so an interrupted run continues where it stopped. A file made with a different model, setting or codebook is refused, which keeps one file to one rater. For a hosted model use `OpenAIRater`, which reads the API key from the environment and never saves it. **It sends every text to that provider**, so do not use it with patient data unless you have approval.

### Check the labels

```python
from epitext import accuracy, kappa, krippendorff_alpha, stability

kappa(df["pvps_a"], df["pvps_b"])
# kappa 0.942, 95% CI 0.914 to 0.965, agreement 97.8%, n = 900
```

| Function | Question | Input |
|---|---|---|
| `kappa`, `pairwise_kappa` | Do two raters agree? | two columns, or one column per rater |
| `krippendorff_alpha` | Do any number of raters agree, with gaps allowed? | one column per rater |
| `stability` | Does one rater repeat its own labels? | one column per run |
| `accuracy` | Do the labels match a reference, such as experts? | labels and reference |

### Estimate prevalence in a full corpus

```python
from epitext import calibration_by_group, corpus_prevalence, distill

result = distill(labeled["text"], labeled["pvps"])       # TF-IDF + logistic regression
labeled["p"] = result.probabilities                      # each text scored by a model that never saw it

checked = labeled[labeled["stratum"] == "random"]        # must be a random sample of the corpus
calibration_by_group(checked["pvps"], checked["p"], checked["subreddit"])

scores = result.model.predict_proba(corpus["text"])[:, 1]
corpus_prevalence(scores, checked["pvps"], checked["p"])
```

`distill` accepts any scikit-learn classifier that takes raw text. To use another model, such as a fine-tuned transformer, pass its held-out and corpus probabilities straight to `corpus_prevalence`.

### Command line

```bash
epitext compare   labels.csv --keyword kw_pain --definition pvps_a --where "stratum == 'random' and subreddit == 'Vasectomy'"
epitext agree     labels.csv --raters pvps_a,pvps_b
epitext label     texts.csv --codebook codebook.md --fields fields.json --output labels.csv
epitext stability run_1.csv run_2.csv run_3.csv --field pvps
epitext distill   labeled.csv --label-col pvps --corpus corpus.csv --check-where "stratum == 'random'"
```

Run any command with `--help` for its options.

## The methods

| Quantity | Method |
|---|---|
| Prevalence interval | Wilson score interval, 95% |
| Keyword to definition ratio | ratio of rates; percentile bootstrap over texts, 5,000 rounds |
| Agreement, two raters | Cohen's kappa; percentile bootstrap, 2,000 rounds |
| Agreement, any number of raters | Krippendorff's alpha for unordered labels; percentile bootstrap, 2,000 rounds |
| Sensitivity, specificity, PPV | Wilson score intervals, 95% |
| Classifier probabilities for labeled texts | stratified 5-fold cross-validation |
| Corpus prevalence | mean predicted probability minus the mean error on a labeled random sample; interval from the bootstrap of that error |

Kappa and alpha measure agreement beyond chance: 0 is what guessing would give and 1 is perfect. The corpus interval reflects error in the classifier. It does not include error in the labels the classifier learned from.

## Validation

**Against labels made by people.** 891 antidepressant reviews from the [PsyTAR](https://doi.org/10.1016/j.dib.2019.103838) dataset; the outcome is the reviewer's own withdrawal symptoms, which people marked in 24.8% of reviews. The definition and keyword rules were committed before any result was seen.

| | Rate | Sensitivity | PPV | Kappa |
|---|---|---|---|---|
| **Qwen3.5 9B with a definition** | **23.3%** | 78.7% (72.9 to 83.6) | 83.7% (78.0 to 88.1) | **0.751** (0.701 to 0.802) |
| Keywords, "withdraw" only | 15.9% | 52.9% (46.4 to 59.4) | 82.4% (75.3 to 87.8) | 0.559 (0.495 to 0.623) |
| Keywords, broad list | 28.4% | 74.2% (68.1 to 79.5) | 64.8% (58.8 to 70.4) | 0.581 (0.519 to 0.641) |

**Against a completed study.** The test suite recomputes the results of [pvps_reddit](https://github.com/datasciencedynamics/pvps_reddit), a study of post-vasectomy pain syndrome on Reddit, from its stored labels. The rates, the ratio, four kappas and the held-out calibration all match to the reported precision.

**Correcting a biased classifier.** A TF-IDF classifier trained on that study's labels averaged 8.2% across 20,588 r/Vasectomy posts, because its training sample was enriched for cases. The corrected estimate was 4.1% (2.9 to 5.3), against 4.5% from the labels themselves.

### Things to know

- **Agreement is not accuracy.** Two LLMs can agree and share the same mistake. Have qualified people label a random sample and use `accuracy`.
- **Set the temperature to 0 where you can.** At its default temperature, a local model mislabeled a clear case in 2 of 10 tries; at temperature 0 it labeled the case correctly. Where you cannot set it, report `stability`.
- **Keywords can miss cases as well as add them.** A pain word overcounted chronic pain about tenfold; the narrow withdrawal rule undercounted by about a third.
- **Look at groups.** An average can match overall while one group is badly off. `calibration_by_group` shows this.
- **Read some of your texts first.** About half of one subreddit in the example study was stories copied from other sites, some with the outcome written in the text.
- **A sample speaks for its source.** Prevalence among forum posts is not prevalence among patients.

## Notebooks and examples

- [`notebooks/00_quickstart.ipynb`](notebooks/00_quickstart.ipynb): the main functions on the public label file, with no other data needed.
- [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb): the four steps in plain language, one small cell at a time. Needs the `pvps_reddit` data next to this repository.
- [`examples/psytar`](examples/psytar): the test against human labels, with its codebook and full results.
- [`examples/`](examples): labeling, rater comparison, stability and distillation scripts for `pvps_reddit`.

Notebooks are committed without outputs; the quickstart is on the documentation site with its results.

## Repository layout

```
epitext/
├── src/epitext/     the package
│   ├── prevalence.py    rates and the keyword to definition ratio
│   ├── rater.py         LLM labeling
│   ├── reliability.py   agreement, stability and accuracy
│   ├── distill.py       classifier training
│   ├── calibration.py   calibration checks and corpus prevalence
│   └── cli.py           command line
├── tests/           unit tests, and labels from the example study (no post text)
├── examples/        scripts for both validation studies
├── notebooks/       quickstart and walkthrough
└── Makefile         venv, install, test, build
```

To work on the package, activate the base conda environment and run `make create_venv`, activate the venv, then `make requirements` and `make test`. See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use `epitext`, please cite it.

```bibtex
@software{shpaner_2026_epitext,
   author       = {Shpaner, Leonid},
   title        = {epitext: measuring how common a clinical outcome is in free text},
   month        = dec,
   year         = 2026,
   publisher    = {Zenodo},
   version      = {0.0.0a2},
   doi          = {10.5281/zenodo.25809557},
   url          = {https://doi.org/10.5281/zenodo.25809557}
}
```

`CITATION.cff` carries the same metadata (GitHub shows it as "Cite this repository"). If you use the PsyTAR example, cite its authors too:

Zolnoori M, Fung KW, Patrick TB, et al. The PsyTAR dataset: From patients generated narratives to a corpus of adverse drug events and effectiveness of psychiatric medications. *Data in Brief*. 2019;24:103838. doi:10.1016/j.dib.2019.103838

## License

MIT. The PsyTAR labels are CC BY 4.0. The review text belongs to AskaPatient, is licensed for research only, and is not included here.

## Author

Leonid Shpaner, University of San Diego and Data Science Dynamics. [leonshpaner.com](https://www.leonshpaner.com)
