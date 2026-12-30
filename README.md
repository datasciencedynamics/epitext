# textprev

Measure how common a clinical outcome is in free text, starting from a written definition.

**Status:** early development. Nothing is usable yet.

Planned modules:

1. **Keyword vs. definition:** compare prevalence from keyword rules with prevalence from a written definition, on the same random sample.
2. **Rater reliability:** agreement between LLM raters, and stability when the same rater labels the same text again.
3. **Distillation:** train a classifier on the labels, check its calibration on held-out text, and estimate prevalence across a full corpus.

The first worked example is [pvps_reddit](https://github.com/datasciencedynamics/pvps_reddit).

## Development setup

```bash
conda activate conda_312
make create_venv
conda deactivate
source textprev_venv/bin/activate
make requirements
make test
```

## License

MIT
