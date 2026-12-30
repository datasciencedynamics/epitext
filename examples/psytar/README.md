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
