"""
Calibration check: can the classifier's average probability stand in for the
label rate?

Prevalence across a full corpus is estimated as the mean predicted probability.
That only works if the mean probability matches the label rate on texts the
classifier did not train on, which is what this module checks.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd

from epitext.prevalence import _binary, prevalence

# Below this many texts a bootstrap interval is meaningless: with one text it
# has zero width and looks perfectly certain.
MIN_FOR_INTERVAL = 10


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

    Parameters
    ----------
    labels : array-like of 0 and 1
        One label per text.
    probabilities : array-like of float
        The model's probability for each of the same texts, from 0 to 1.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    Calibration
        ``n``, ``positives``, ``label_rate``, ``label_ci_low``,
        ``label_ci_high``, ``mean_probability``, ``difference``,
        ``diff_ci_low`` and ``diff_ci_high``.

    Notes
    -----
    ``difference`` is the mean probability minus the label rate, so above zero
    means the model overestimates. Its interval shows how large an error the
    sample cannot rule out: a wide interval means too few texts, even when the
    difference itself is close to zero. With fewer than 10 texts the interval is
    left blank (NaN).
    """
    y = _binary(labels, "labels")
    p = np.asarray(probabilities, dtype=float)
    if p.shape != y.shape:
        raise ValueError("labels and probabilities must cover the same texts")
    if not ((p >= 0) & (p <= 1)).all():  # also catches missing values
        raise ValueError("probabilities must be between 0 and 1, with none missing")

    rate = prevalence(y)
    gap = p - y
    lo = hi = np.nan
    if len(y) >= MIN_FOR_INTERVAL:
        rng = np.random.default_rng(seed)
        boots = [gap[rng.integers(0, len(y), len(y))].mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
    return Calibration(
        rate.n, rate.positives, rate.rate, rate.ci_low, rate.ci_high,
        float(p.mean()), float(gap.mean()), float(lo), float(hi),
    )


def calibration_by_group(labels, probabilities, groups, n_boot=2000, seed=42):
    """Run :func:`calibration_check` overall and within each group.

    An overall average can hide a group the model gets badly wrong, because
    errors in opposite directions cancel out.

    Parameters
    ----------
    labels : array-like of 0 and 1
        One label per text.
    probabilities : array-like of float
        The model's probability for each of the same texts.
    groups : array-like
        The group each text belongs to, with none missing.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    pandas.DataFrame
        One row for all texts, then one row per group, with the columns of
        :func:`calibration_check`.
    """
    df = pd.DataFrame({"y": np.asarray(labels), "p": np.asarray(probabilities),
                       "group": np.asarray(groups)})
    if df["group"].isna().any():
        raise ValueError("every text needs a group")
    rows = [("all", df), *df.groupby("group")]
    return pd.DataFrame([
        {"group": name, **calibration_check(g["y"], g["p"], n_boot, seed)._asdict()}
        for name, g in rows
    ])


class CorpusPrevalence(NamedTuple):
    mean_probability: float
    adjusted: float
    ci_low: float
    ci_high: float
    n_corpus: int
    n_checked: int


def corpus_prevalence(corpus_probabilities, labels, probabilities, n_boot=2000, seed=42):
    """Prevalence in a full corpus, corrected with a labeled random sample.

    Parameters
    ----------
    corpus_probabilities : array-like of float
        The model's probability for every text in the corpus.
    labels : array-like of 0 and 1
        Labels for a random sample of that same corpus, at least 10 texts.
    probabilities : array-like of float
        Probabilities for the sample, from a model that did not train on it.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    CorpusPrevalence
        ``mean_probability``, ``adjusted``, ``ci_low``, ``ci_high``,
        ``n_corpus`` and ``n_checked``.

    Notes
    -----
    ``mean_probability`` is the plain average over the corpus. ``adjusted``
    subtracts the model's average error on the sample, and its 95% interval
    carries over how uncertain that error is. The interval covers error in the
    classifier, not error in the labels it was trained on.
    """
    p = np.asarray(corpus_probabilities, dtype=float)
    if len(p) == 0 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("corpus_probabilities must be between 0 and 1, with none missing")
    check = calibration_check(labels, probabilities, n_boot, seed)
    if check.n < MIN_FOR_INTERVAL:
        raise ValueError(f"need at least {MIN_FOR_INTERVAL} labeled texts to correct the "
                         f"estimate, got {check.n}")
    mean = float(p.mean())
    adjusted, lo, hi = np.clip(
        [mean - check.difference, mean - check.diff_ci_high, mean - check.diff_ci_low], 0, 1)
    return CorpusPrevalence(mean, float(adjusted), float(lo), float(hi), len(p), check.n)
