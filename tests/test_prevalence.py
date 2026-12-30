"""Check the prevalence functions against the published pvps_reddit numbers."""

from pathlib import Path

import pandas as pd
import pytest

from epitext import prevalence, prevalence_ratio

LABELS = Path(__file__).parent / "fixtures" / "labels.csv"


@pytest.fixture(scope="module")
def vas():
    """The 691 randomly sampled r/Vasectomy posts."""
    df = pd.read_csv(LABELS)
    return df[(df["stratum"] == "random") & (df["subreddit"] == "Vasectomy")]


@pytest.mark.parametrize(
    "column, percent", [("kw_pain", 48.6), ("kw_pain_dur", 27.5), ("pvps_a", 4.6)]
)
def test_rates_match_paper(vas, column, percent):
    result = prevalence(vas[column])
    assert result.n == 691
    assert round(100 * result.rate, 1) == percent


def test_codebook_interval_matches_paper(vas):
    result = prevalence(vas["pvps_a"])
    assert round(100 * result.ci_low, 1) == 3.3
    assert round(100 * result.ci_high, 1) == 6.5


def test_ratio_matches_paper(vas):
    result = prevalence_ratio(vas["kw_pain"], vas["pvps_a"])
    assert [round(v, 1) for v in result[:3]] == [10.5, 7.8, 15.3]


def test_zero_positives_keeps_interval_in_range():
    result = prevalence([0] * 20)
    assert result.rate == 0
    assert result.ci_low == 0
    assert 0 < result.ci_high < 1


@pytest.mark.parametrize("bad", [[], [0, 1, 2], [0, 1, None]])
def test_bad_labels_are_rejected(bad):
    with pytest.raises(ValueError):
        prevalence(bad)


def test_ratio_rejects_mismatched_or_empty_definition():
    with pytest.raises(ValueError, match="same texts"):
        prevalence_ratio([1, 0, 1], [1, 0])
    with pytest.raises(ValueError, match="undefined"):
        prevalence_ratio([1, 0, 1], [0, 0, 0])


def test_ratio_warns_when_rounds_are_skipped():
    with pytest.warns(UserWarning, match="skipped"):
        prevalence_ratio([1, 1, 0, 0], [1, 0, 0, 0], n_boot=200)
