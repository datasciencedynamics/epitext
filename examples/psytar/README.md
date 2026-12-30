# PsyTAR: are the LLM's labels correct?

Tests `epitext` against labels made by people. The question: how many patients
reviewing an antidepressant report their own withdrawal symptoms, and how far
off is counting the word "withdrawal"?

## Get the data

Download it (free) from [AskaPatient](https://www.askapatient.com/research/pharmacovigilance/corpus-ades-psychiatric-medications.asp)
and unzip it into `data/psytar/`.

The labels are CC BY 4.0. The reviews belong to AskaPatient and may be used only
for research, and not shared. Do not commit them or send them to a hosted LLM.
This example runs on a local model for that reason.

## Run

```bash
python examples/psytar/run.py
```

## Results

Qwen3.5 9B, temperature 0, 30 December 2026, 891 reviews.

| | rate (95% CI) | rate / human rate |
|---|---|---|
| human labels | 24.8% (22.1 to 27.7) | |
| LLM | 23.3% (20.7 to 26.2) | 0.94 (0.87 to 1.02) |
| keywords, narrow | 15.9% (13.7 to 18.5) | 0.64 (0.56 to 0.72) |
| keywords, broad | 28.4% (25.5 to 31.4) | 1.14 (1.04 to 1.27) |

| against human labels | sensitivity | specificity | PPV | kappa |
|---|---|---|---|---|
| LLM | 78.7% (72.9 to 83.6) | 94.9% (93.0 to 96.3) | 83.7% (78.0 to 88.1) | 0.751 (0.701 to 0.802) |
| keywords, narrow | 52.9% (46.4 to 59.4) | 96.3% (94.5 to 97.5) | 82.4% (75.3 to 87.8) | 0.559 (0.495 to 0.623) |
| keywords, broad | 74.2% (68.1 to 79.5) | 86.7% (83.9 to 89.1) | 64.8% (58.8 to 70.4) | 0.581 (0.519 to 0.641) |

The LLM and the human labels disagreed on 81 reviews: 34 marked only by the LLM
and 47 marked only by people.

## Notes

- The dataset labels sentences. A review counts as positive if any of its
  sentences is labeled `WD`. Withdrawal the reviewer did not experience
  personally has a different label in the dataset (`Findings`).
- The human labels are not perfect: the authors report a kappa of 0.78 between
  coders for sentence labels.
- `codebook.md` and the keyword rules were fixed before any results were seen.

## Cite

Zolnoori M, et al. The PsyTAR dataset: From patients generated narratives to a
corpus of adverse drug events and effectiveness of psychiatric medications.
Data in Brief. 2019;24:103838. https://doi.org/10.1016/j.dib.2019.103838
