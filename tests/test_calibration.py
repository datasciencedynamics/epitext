"""Check the calibration function against the published pvps_reddit numbers."""

from pathlib import Path

import pandas as pd
import pytest

from epitext import calibration_check

LABELS = Path(__file__).parent / "fixtures" / "labels.csv"


@pytest.mark.parametrize(
    "subreddit, n, positives, label_pct, mean_p_pct",
    [("Vasectomy", 135, 4, 3.0, 3.3), ("postvasectomypain", 15, 9, 60.0, 60.5)],
)
def test_matches_pvps_reddit(subreddit, n, positives, label_pct, mean_p_pct):
    df = pd.read_csv(LABELS)
    held = df[(df["stratum"] == "random") & (df["held_out"] == 1)
              & (df["subreddit"] == subreddit)]
    result = calibration_check(held["pvps_a"], held["p_pvps"])
    assert (result.n, result.positives) == (n, positives)
    assert round(100 * result.label_rate, 1) == label_pct
    assert round(100 * result.mean_probability, 1) == mean_p_pct
    assert result.diff_ci_low < result.difference < result.diff_ci_high


def test_overestimating_model_is_caught():
    # 10% positive, but the model says 50% for every text
    result = calibration_check([1] * 20 + [0] * 180, [0.5] * 200)
    assert result.difference == pytest.approx(0.4)
    assert result.diff_ci_low > 0


def test_bad_probabilities_are_rejected():
    with pytest.raises(ValueError, match="same texts"):
        calibration_check([0, 1], [0.5])
    for bad in (1.2, None):
        with pytest.raises(ValueError, match="between 0 and 1"):
            calibration_check([0, 1], [0.5, bad])
