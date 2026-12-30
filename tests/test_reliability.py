"""Check the reliability functions against the published pvps_reddit numbers."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epitext import accuracy, kappa, krippendorff_alpha, pairwise_kappa, stability

LABELS = Path(__file__).parent / "fixtures" / "labels.csv"


@pytest.fixture(scope="module")
def labels():
    """All 1,500 posts, in the row order the published bootstrap used."""
    return pd.read_csv(LABELS).sort_values("order_a")


@pytest.mark.parametrize(
    "field, expected, percent",
    [
        ("pvps", [0.942, 0.914, 0.965], 97.8),
        ("stage", [0.920, 0.898, 0.941], 94.7),
        ("regret", [0.802, 0.717, 0.875], 97.4),
        ("secondhand", [0.711, 0.608, 0.800], 96.4),
    ],
)
def test_kappa_matches_pvps_reddit(labels, field, expected, percent):
    result = kappa(labels[f"{field}_a"], labels[f"{field}_b"])
    assert result.n == 900  # rater B labeled 900 of the 1,500 posts
    assert [round(v, 3) for v in result[:3]] == expected
    assert round(100 * result.percent_agreement, 1) == percent


def test_alpha_matches_reference_value():
    # Three raters with gaps. Expected value from the krippendorff package.
    x = np.nan
    ratings = pd.DataFrame({
        "r1": [x, x, x, x, x, 3, 4, 1, 2, 1, 1, 3, 3, x, 3],
        "r2": [1, x, 2, 1, 3, 3, 4, 3, x, x, x, x, x, x, x],
        "r3": [x, x, 2, 1, 3, 4, 4, x, 2, 1, 1, 3, 3, x, 4],
    })
    assert krippendorff_alpha(ratings, n_boot=50).value == pytest.approx(0.691358, abs=1e-6)


def test_perfect_agreement_scores_one():
    same = pd.DataFrame({"r1": [0, 1, 1, 0], "r2": [0, 1, 1, 0]})
    assert kappa(same["r1"], same["r2"], n_boot=50).value == 1
    assert krippendorff_alpha(same, n_boot=50).value == 1


def test_pairwise_covers_every_pair():
    rng = np.random.default_rng(0)
    ratings = pd.DataFrame(rng.integers(0, 2, (50, 3)), columns=["a", "b", "c"])
    table = pairwise_kappa(ratings, n_boot=50)
    assert list(zip(table["rater_1"], table["rater_2"])) == [("a", "b"), ("a", "c"), ("b", "c")]


def test_undefined_cases_are_rejected():
    with pytest.raises(ValueError, match="same texts"):
        kappa([0, 1], [0, 1, 1])
    with pytest.raises(ValueError, match="every label is the same"):
        kappa([1, 1, 1], [1, 1, 1])
    with pytest.raises(ValueError, match="no text"):
        kappa([1, None], [None, 1])
    with pytest.raises(ValueError, match="every label is the same"):
        krippendorff_alpha(pd.DataFrame({"r1": [1, 1], "r2": [1, 1]}))


def test_stability_counts_texts_labeled_the_same_every_time():
    runs = pd.DataFrame({"run1": [1, 0, 0, 1], "run2": [1, 0, 1, None], "run3": [1, 0, 0, 1]})
    result = stability(runs)  # the last text is missing a run, so it is left out
    assert (result.n, result.runs) == (3, 3)
    assert result.unanimous == pytest.approx(2 / 3)


def test_accuracy_against_a_reference():
    #            3 cases, 2 found     5 non-cases, 1 false alarm
    result = accuracy([1, 1, 0, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0])
    assert (result.sensitivity.positives, result.sensitivity.n) == (2, 3)
    assert (result.specificity.positives, result.specificity.n) == (4, 5)
    assert (result.ppv.positives, result.ppv.n) == (2, 3)
    with pytest.raises(ValueError, match="both cases and non-cases"):
        accuracy([1, 0], [1, 1])
