"""
Keyword vs. definition: how common is an outcome under each way of counting?

prevalence        share of texts labeled 1, with a Wilson 95% interval
prevalence_ratio  keyword rate / definition rate, with a bootstrap 95% interval
"""

import warnings
from typing import NamedTuple

import numpy as np

Z_95 = 1.96


class Prevalence(NamedTuple):
    rate: float
    ci_low: float
    ci_high: float
    positives: int
    n: int


class Ratio(NamedTuple):
    ratio: float
    ci_low: float
    ci_high: float
    n: int


def _binary(labels, name):
    """Return labels as a 0/1 integer array, or raise if they are anything else."""
    x = np.asarray(labels, dtype=float)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty list or column")
    if not np.isin(x, [0, 1]).all():  # also catches missing values
        raise ValueError(f"{name} must contain only 0 and 1, with no missing values")
    return x.astype(int)


def prevalence(labels):
    """Share of texts labeled 1, with a Wilson 95% interval.

    Wilson intervals stay sensible for rare outcomes and small samples, where
    the usual ``p +/- 1.96 * SE`` interval can go below zero.

    Parameters
    ----------
    labels : array-like of 0 and 1
        One label per text, with no missing values.

    Returns
    -------
    Prevalence
        ``rate``, ``ci_low``, ``ci_high``, ``positives`` and ``n``.

    Examples
    --------
    >>> result = prevalence([1] * 32 + [0] * 659)
    >>> print(f"{result.rate:.1%} ({result.ci_low:.1%} to {result.ci_high:.1%})")
    4.6% (3.3% to 6.5%)
    """
    x = _binary(labels, "labels")
    n, k = len(x), int(x.sum())
    p = k / n
    denom = 1 + Z_95**2 / n
    centre = (p + Z_95**2 / (2 * n)) / denom
    half = Z_95 * np.sqrt(p * (1 - p) / n + Z_95**2 / (4 * n**2)) / denom
    return Prevalence(p, float(max(centre - half, 0)), float(min(centre + half, 1)), k, n)


def prevalence_ratio(keyword, definition, n_boot=5000, seed=42):
    """How many times higher the keyword rate is than the definition rate.

    Each bootstrap round redraws whole texts, so a text's two labels always
    stay together.

    Parameters
    ----------
    keyword : array-like of 0 and 1
        1 if the keyword rule matched the text.
    definition : array-like of 0 and 1
        1 if the text meets the definition. Same texts, same order.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    Ratio
        ``ratio``, ``ci_low``, ``ci_high`` and ``n``. A ratio of 10 means the
        keyword rate is ten times the definition rate.
    """
    kw = _binary(keyword, "keyword")
    de = _binary(definition, "definition")
    if len(kw) != len(de):
        raise ValueError("keyword and definition must cover the same texts")
    if de.sum() == 0:
        raise ValueError("no text meets the definition, so the ratio is undefined")

    n = len(kw)
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(n_boot):
        # One seed per round, the same scheme as pandas' DataFrame.sample. This
        # reproduces the published pvps_reddit interval exactly.
        i = np.random.RandomState(rng.integers(1e9)).randint(0, n, n)
        if de[i].sum() > 0:
            ratios.append(kw[i].sum() / de[i].sum())

    dropped = n_boot - len(ratios)
    if dropped:
        warnings.warn(
            f"{dropped} of {n_boot} bootstrap rounds had no text meeting the "
            "definition and were skipped; the interval may be too narrow",
            stacklevel=2,
        )
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return Ratio(float(kw.sum() / de.sum()), float(lo), float(hi), n)
