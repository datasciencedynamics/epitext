"""
Rater reliability: do different raters give the same texts the same labels?

kappa               two raters: Cohen's kappa with a bootstrap 95% interval
pairwise_kappa      three or more raters: kappa for every pair
krippendorff_alpha  any number of raters: one overall agreement score
stability           one rater, several runs: does it repeat its own labels?
accuracy            one rater against reference labels, such as experts' labels

Labels can be 0/1 or categories such as "early" and "late".
"""

from itertools import combinations
from typing import NamedTuple

import numpy as np
import pandas as pd

from epitext.prevalence import Prevalence, _binary, prevalence


class Agreement(NamedTuple):
    value: float
    ci_low: float
    ci_high: float
    percent_agreement: float
    n: int


class Alpha(NamedTuple):
    value: float
    ci_low: float
    ci_high: float
    n: int


class Stability(NamedTuple):
    unanimous: float
    ci_low: float
    ci_high: float
    n: int
    runs: int


class Accuracy(NamedTuple):
    sensitivity: Prevalence
    specificity: Prevalence
    ppv: Prevalence


def _kappa_from_table(table):
    """Cohen's kappa from a square table of counts, rater A by rater B."""
    n = table.sum()
    observed = np.trace(table) / n
    expected = (table.sum(axis=1) @ table.sum(axis=0)) / n**2
    return np.nan if expected == 1 else (observed - expected) / (1 - expected)


def kappa(a, b, n_boot=2000, seed=42):
    """Cohen's kappa for two raters, with a bootstrap 95% interval.

    1 is perfect agreement and 0 is what chance alone would give. Only texts
    that both raters labeled are used.

    Parameters
    ----------
    a, b : array-like
        Each rater's labels, for the same texts in the same order. Labels can
        be 0/1 or categories, and can be missing.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    Agreement
        ``value``, ``ci_low``, ``ci_high``, ``percent_agreement`` and ``n``,
        the number of texts both raters labeled.
    """
    a, b = pd.Series(np.asarray(a)), pd.Series(np.asarray(b))
    if len(a) != len(b):
        raise ValueError("both raters must cover the same texts in the same order")
    both = a.notna() & b.notna()
    a, b = a[both].to_numpy(), b[both].to_numpy()
    n = len(a)
    if n == 0:
        raise ValueError("no text was labeled by both raters")

    # Give each label a number, then each (A, B) pair a cell in the table.
    codes, labels = pd.factorize(np.concatenate([a, b]))
    k = len(labels)
    if k < 2:
        raise ValueError("every label is the same, so kappa is undefined")
    cell = codes[:n] * k + codes[n:]

    def compute(cells):
        return _kappa_from_table(np.bincount(cells, minlength=k * k).reshape(k, k))

    rng = np.random.default_rng(seed)
    boots = [compute(cell[rng.integers(0, n, n)]) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Agreement(
        float(compute(cell)), float(lo), float(hi), float((codes[:n] == codes[n:]).mean()), n
    )


def pairwise_kappa(ratings, n_boot=2000, seed=42):
    """Cohen's kappa for every pair of raters.

    Parameters
    ----------
    ratings : pandas.DataFrame
        One row per text and one column per rater.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    pandas.DataFrame
        One row per pair: ``rater_1``, ``rater_2``, ``kappa``, ``ci_low``,
        ``ci_high``, ``percent_agreement`` and ``n``.
    """
    if ratings.shape[1] < 2:
        raise ValueError("ratings needs at least two rater columns")
    rows = [
        {"rater_1": r1, "rater_2": r2,
         **kappa(ratings[r1], ratings[r2], n_boot, seed)._asdict()}
        for r1, r2 in combinations(ratings.columns, 2)
    ]
    return pd.DataFrame(rows).rename(columns={"value": "kappa"})


def krippendorff_alpha(ratings, n_boot=2000, seed=42):
    """Krippendorff's alpha for unordered labels, with a bootstrap 95% interval.

    Reads like kappa (1 is perfect, 0 is chance) but takes any number of raters
    and allows gaps. Texts with fewer than two labels are left out.

    Parameters
    ----------
    ratings : pandas.DataFrame
        One row per text and one column per rater.
    n_boot : int
        Number of bootstrap rounds.
    seed : int
        Random seed, so the interval is the same every time.

    Returns
    -------
    Alpha
        ``value``, ``ci_low``, ``ci_high`` and ``n``.
    """
    # counts[i, j] = how many raters gave text i the label j
    codes, labels = pd.factorize(ratings.to_numpy(dtype=object).ravel())
    codes = codes.reshape(ratings.shape)  # missing labels get code -1
    counts = np.stack([(codes == j).sum(axis=1) for j in range(len(labels))], axis=1)
    counts = counts[counts.sum(axis=1) >= 2]
    n = len(counts)
    if n == 0:
        raise ValueError("no text has labels from two or more raters")
    if (counts.sum(axis=0) > 0).sum() < 2:
        raise ValueError("every label is the same, so alpha is undefined")

    m = counts.sum(axis=1)  # labels per text
    disagree = (m**2 - (counts**2).sum(axis=1)) / (m - 1)  # within each text

    def compute(i):
        totals = counts[i].sum(axis=0)
        all_labels = totals.sum()
        by_chance = all_labels**2 - (totals**2).sum()
        if by_chance == 0:
            return np.nan
        return 1 - (all_labels - 1) * disagree[i].sum() / by_chance

    rng = np.random.default_rng(seed)
    boots = [compute(rng.integers(0, n, n)) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Alpha(float(compute(np.arange(n))), float(lo), float(hi), n)


def stability(ratings):
    """Share of texts that got the same label in every run of one rater.

    Parameters
    ----------
    ratings : pandas.DataFrame
        One row per text and one column per run. Texts missing a label in any
        run are left out.

    Returns
    -------
    Stability
        ``unanimous``, ``ci_low``, ``ci_high``, ``n`` and ``runs``.

    Notes
    -----
    For a rare outcome, read this next to :func:`krippendorff_alpha`: labeling
    everything 0 is also "stable".
    """
    if ratings.shape[1] < 2:
        raise ValueError("ratings needs at least two run columns")
    complete = ratings.dropna()
    same = prevalence((complete.nunique(axis=1) == 1).astype(int))
    return Stability(same.rate, same.ci_low, same.ci_high, same.n, ratings.shape[1])


def accuracy(labels, reference):
    """Compare 0/1 labels with reference labels, such as those made by people.

    Parameters
    ----------
    labels : array-like of 0 and 1
        The labels to test.
    reference : array-like of 0 and 1
        The labels taken as correct, for the same texts in the same order.

    Returns
    -------
    Accuracy
        Three results, each with a Wilson 95% interval and its counts:
        ``sensitivity``, the share of true cases labeled 1; ``specificity``,
        the share of non-cases labeled 0; and ``ppv``, the share of texts
        labeled 1 that are true cases.

    Notes
    -----
    This is only as good as the reference: people disagree with each other too.
    """
    y, ref = _binary(labels, "labels"), _binary(reference, "reference")
    if len(y) != len(ref):
        raise ValueError("labels and reference must cover the same texts")
    if ref.min() == ref.max():
        raise ValueError("the reference needs both cases and non-cases")
    if y.sum() == 0:
        raise ValueError("no text was labeled 1, so ppv is undefined")
    return Accuracy(prevalence(y[ref == 1]), prevalence(1 - y[ref == 0]), prevalence(ref[y == 1]))
