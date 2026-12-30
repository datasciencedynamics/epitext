"""
Calibration check: can the classifier's average probability stand in for the
label rate?

Prevalence across a full corpus is estimated as the mean predicted probability.
That only works if the mean probability matches the label rate on texts the
classifier did not train on, which is what this module checks.
"""

from typing import NamedTuple

import numpy as np

from epitext.prevalence import _binary, prevalence


class Calibration(NamedTuple):
    n: int
    positives: int
    label_rate: float
    label_ci_low: float
    label_ci_high: float
    mean_probability: float
    difference: float
    diff_ci_low: float
    diff_ci_high: float


def calibration_check(labels, probabilities, n_boot=2000, seed=42):
    """Compare the mean predicted probability with the label rate.

    Use a random sample of texts that were held out of training. A model scores
    its own training texts too well, and a sample enriched for positives does
    not represent the corpus.

    difference is mean probability minus label rate, so above zero means the
    model overestimates. Its bootstrap 95% interval shows how large an error
    the sample cannot rule out: a wide interval means too few texts, even when
    the difference itself is close to zero.
    """
    y = _binary(labels, "labels")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != y.shape:
        raise ValueError("labels and probabilities must cover the same texts")
    if not ((p >= 0) & (p <= 1)).all():  # also catches missing values
        raise ValueError("probabilities must be between 0 and 1, with none missing")

    rate = prevalence(y)
    gap = p - y
    rng = np.random.default_rng(seed)
    boots = [gap[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return Calibration(
        rate.n, rate.positives, rate.rate, rate.ci_low, rate.ci_high,
        float(p.mean()), float(gap.mean()), float(lo), float(hi),
    )
