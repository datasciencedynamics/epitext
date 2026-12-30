# epitext

Measure how common a clinical outcome is in free text, using a written definition.

Counting keywords is the usual way to do this, and it can be badly wrong. In a random sample of 691 posts from r/Vasectomy, 48.6% contain a pain word, but only 4.6% describe chronic pain under a clinical definition. `epitext` helps you:

1. **Compare** keyword counts with a written definition on the same texts.
2. **Label** texts with an LLM that follows your definition, on your own computer if you like.
3. **Check** whether different LLMs agree, and whether one LLM repeats its own answers.
4. **Train** a small classifier on those labels, test its calibration, and estimate prevalence across a full corpus.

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

## What it cannot tell you

- **Agreement is not accuracy.** Two LLMs can agree and both be wrong. Only labels from qualified people can show that the labels are correct.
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

## License

MIT
