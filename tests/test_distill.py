"""Check distillation on made-up texts with a known pattern."""

import numpy as np
import pytest

from epitext import distill


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    texts = [f"{'pain for years' if y else 'feeling fine'} post {rng.integers(50)}" for y in labels]
    return texts, labels


def test_learns_the_pattern_and_scores_new_texts(data):
    result = distill(*data)
    assert len(result.probabilities) == 200
    new = result.model.predict_proba(["pain for years", "feeling fine"])[:, 1]
    assert new[0] > 0.9 and new[1] < 0.1


def test_probabilities_come_from_models_that_did_not_see_the_text():
    # Labels are random, so an honest score cannot predict them. A model scoring
    # its own training texts would look nearly perfect here.
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 300)
    texts = [" ".join(rng.choice(list("abcdefghijklmnop"), 12) + "x") for _ in labels]
    p = distill(texts, labels).probabilities
    assert abs(p[labels == 1].mean() - p[labels == 0].mean()) < 0.15


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="same length"):
        distill(["a", "b"], [0, 1, 1])
    with pytest.raises(ValueError, match="at least 5"):
        distill(["a"] * 20, [1] * 2 + [0] * 18)
