<p align="left">
  <img src="https://raw.githubusercontent.com/datasciencedynamics/datasciencedynamics.github.io/refs/heads/main/Astro/public/data_science_dynamics_logo.svg" alt="Data Science Dynamics" width="250"/>
</p>
<table border="0" cellspacing="0" cellpadding="0">
  <tr>
    <td valign="middle">
      <h1>epitext</h1>
      <p><b>How many people in a pile of text have a certain health problem?</b> <code>epitext</code> is a Python library that answers this with a written definition. An LLM applies the definition to each text, the library checks whether the LLM can be trusted, and a small classifier scales the answer up to a full corpus.</p>
    </td>
    <td valign="middle" width="200" align="center">
      <img src="https://raw.githubusercontent.com/datasciencedynamics/epitext/refs/heads/main/assets/logo.svg" alt="epitext" width="200"/>
    </td>
  </tr>
</table>

Say you want to know how many men posting on Reddit have chronic pain after a vasectomy.

1. **Counting a word misleads you.** 48.6% of posts in our sample contain a word like "pain". Many of those men are asking what to expect, or are sore two days after surgery.
2. **A written definition fixes that.** You write down what counts, such as "pain 3 months or more after the procedure". A large language model (LLM) reads every post and applies it. Now it is 4.6%.
3. **Then you check the LLM.** Does a second LLM agree? Does it repeat its own answers? Does it agree with people?
4. **Then you scale up.** A small, fast classifier learns from the LLM and scores every post. `epitext` measures how far off it is and corrects the result.

New here? The [walkthrough notebook](https://github.com/datasciencedynamics/epitext/blob/main/notebooks/walkthrough.ipynb) explains each step in plain words.

**Status:** early development. Function names may still change.

## Install

```bash
pip install git+https://github.com/datasciencedynamics/epitext
```

Labeling needs [Ollama](https://ollama.com) and a model, for example `ollama pull qwen3.5:9b`. Everything else runs without it.

## Try it

The repository includes a small file of labels from the example study. Clone it, then run these from its folder.

**Keyword vs. definition**

```bash
epitext compare tests/fixtures/labels.csv --keyword kw_pain --definition pvps_a \
    --where "stratum == 'random' and subreddit == 'Vasectomy'"
```

```
n = 691
keyword     48.6% (44.9% to 52.3%), 336 texts
definition  4.6% (3.3% to 6.5%), 32 texts
ratio       10.5 (7.8 to 15.3)
```

**Agreement between raters**

```bash
epitext agree tests/fixtures/labels.csv --raters pvps_a,pvps_b
```

```
pvps_a vs pvps_b: kappa 0.942 (0.914 to 0.965), agreement 97.8%, n = 900
```

## Label your own texts

You need three files:

- `texts.csv` with an `id` and a `text` column
- `codebook.md`, your definition in plain words, with rules for hard cases
- `fields.json`, the labels to fill in and their allowed values: `{"pvps": [0, 1]}`

```bash
epitext label texts.csv --codebook codebook.md --fields fields.json --output labels.csv
```

Each label is saved as it is made, with the exact model and settings, so you can stop and rerun the same command to continue. By default, texts go only to Ollama on your own computer.

### Check that the labels are repeatable

An LLM can label the same text differently each time. In one test, a local model at its default temperature got a clear case wrong 2 times in 10, and never at temperature 0. `epitext` uses temperature 0 for local models. Some hosted models do not let you set it, so measure how much their labels move:

```bash
for seed in 1 2 3; do
    epitext label texts.csv --codebook codebook.md --fields fields.json \
        --temperature 1 --seed $seed --output run_$seed.csv
done
epitext stability run_1.csv run_2.csv run_3.csv --field pvps
```

### Use another provider

Any OpenAI-compatible API works, hosted or local (OpenAI, vLLM, LM Studio and others):

```bash
export OPENAI_API_KEY=...
epitext label texts.csv --codebook codebook.md --fields fields.json --output labels.csv \
    --model MODEL_NAME --base-url https://api.openai.com/v1
```

**This sends every text to that provider and may cost money.** Do not send patient data unless you have approval. Your key is read from the environment and never saved. Labeling stops after 10 failures in a row, so a wrong setting cannot run up a bill.

## Estimate prevalence in a full corpus

```bash
epitext distill labeled.csv --label-col pvps --corpus all_texts.csv \
    --check-where "stratum == 'random'" --group-col subreddit
```

A classifier's average probability can be far off, so `epitext` measures its error on a random labeled sample and corrects for it. In the example study, a simple classifier put r/Vasectomy at 8.2%. The corrected estimate was 4.1% (95% CI 2.9 to 5.3), in line with 4.5% from the labels themselves.

## Python

```python
import pandas as pd
from epitext import prevalence, prevalence_ratio, kappa

df = pd.read_csv("tests/fixtures/labels.csv")
vas = df[(df["stratum"] == "random") & (df["subreddit"] == "Vasectomy")]

prevalence(vas["pvps_a"])                         # rate, 95% interval, counts
prevalence_ratio(vas["kw_pain"], vas["pvps_a"])   # how much keywords overcount
kappa(df["pvps_a"], df["pvps_b"])                 # agreement between two raters
```

| function | what it does |
|---|---|
| `prevalence`, `prevalence_ratio` | rates with intervals, and keyword rate divided by definition rate |
| `OllamaRater`, `OpenAIRater`, `label_texts` | label texts with a local or hosted LLM |
| `kappa`, `pairwise_kappa`, `krippendorff_alpha` | agreement between raters |
| `accuracy` | sensitivity, specificity and PPV against reference labels |
| `stability` | does one rater repeat its own labels? |
| `distill` | train a classifier on the labels |
| `calibration_check`, `calibration_by_group` | does the average probability match the label rate? |
| `corpus_prevalence` | corrected prevalence in a full corpus |

`examples/` has the scripts used for the example study, [pvps_reddit](https://github.com/datasciencedynamics/pvps_reddit), and `examples/psytar/`, which tests LLM labels against labels made by people.

## Does it work?

We compared a small local model (Qwen3.5 9B) with labels made by people, on 891 antidepressant reviews from the [PsyTAR](https://doi.org/10.1016/j.dib.2019.103838) dataset. The definition and keyword rules were [committed](https://github.com/datasciencedynamics/epitext/blob/main/examples/psytar/codebook.md) before any results were seen.

| | rate | sensitivity | PPV | kappa with human labels |
|---|---|---|---|---|
| human labels | 24.8% | | | |
| **LLM with a definition** | **23.3%** | 78.7% (72.9 to 83.6) | 83.7% (78.0 to 88.1) | **0.751** (0.701 to 0.802) |
| keywords, "withdraw" only | 15.9% | 52.9% (46.4 to 59.4) | 82.4% (75.3 to 87.8) | 0.559 (0.495 to 0.623) |
| keywords, broad list | 28.4% | 74.2% (68.1 to 79.5) | 64.8% (58.8 to 70.4) | 0.581 (0.519 to 0.641) |

- **Sensitivity:** of the reviews people marked, how many were caught
- **PPV:** of the reviews that were flagged, how many people agreed with
- **Kappa:** agreement beyond what guessing would give, from 0 (guessing) to 1 (perfect)

Counting words can also miss cases: only 15.9% of these reviews contain a form of "withdraw", but people found withdrawal symptoms in 24.8%.

The LLM agreed with people clearly better than either keyword rule. It was not perfect: it missed about 1 in 5 of the reviews that people marked. A long keyword list came fairly close on the overall rate, but about 1 in 3 of the reviews it flagged were wrong. This is one topic and one small model, so test it on your own texts. Details are in [`examples/psytar`](https://github.com/datasciencedynamics/epitext/blob/main/examples/psytar).

## What it cannot tell you

- **Agreement is not accuracy.** Two LLMs can agree and both be wrong. To find out, have qualified people label a random sample, then use `accuracy`.
- **A sample speaks for its source.** Prevalence among forum posts is not prevalence among patients.
- **Check your corpus for copied text.** Reposted stories, or notes that state the outcome, can distort every number here. Read some of your texts first.

## Development

```bash
conda activate conda_312
make create_venv
conda deactivate
source epitext_venv/bin/activate
make requirements
make test
```

## Contributing and citing

See [CONTRIBUTING.md](https://github.com/datasciencedynamics/epitext/blob/main/CONTRIBUTING.md) to report a problem or suggest a change, and [CITATION.cff](https://github.com/datasciencedynamics/epitext/blob/main/CITATION.cff) to cite `epitext`. Changes are listed in [CHANGELOG.md](https://github.com/datasciencedynamics/epitext/blob/main/CHANGELOG.md).

## License

MIT
