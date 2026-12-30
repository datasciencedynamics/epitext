"""
Distillation: train a classifier on LLM labels, so a full corpus can be scored
quickly, for free, and without sending any text to an LLM.
"""

from typing import Any, NamedTuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from epitext.prevalence import _binary


class Distilled(NamedTuple):
    model: Any
    probabilities: np.ndarray


def default_model():
    """Word and word-pair TF-IDF with logistic regression.

    Classes are not reweighted. Reweighting helps find rare positives, but it
    inflates the probabilities, and prevalence is computed from those.
    """
    # scikit-learn 1.10 replaced C with alpha = 1 / C.
    new_name = "alpha" in LogisticRegression().get_params()
    strength = {"alpha": 0.1} if new_name else {"C": 10}
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, **strength),
    )


def distill(texts, labels, model=None, n_folds=5, seed=42):
    """Train a classifier on labeled texts.

    Parameters
    ----------
    texts : array-like of str
        The labeled texts.
    labels : array-like of 0 and 1
        One label per text.
    model : scikit-learn classifier, optional
        Any classifier that takes raw text and has ``predict_proba``. The
        default is TF-IDF with logistic regression.
    n_folds : int
        Number of cross-validation folds. Each label needs at least this many
        texts.
    seed : int
        Random seed for the folds.

    Returns
    -------
    Distilled
        ``model``, trained on all the texts, and ``probabilities``, one per
        text from cross-validation.

    Notes
    -----
    Each of the returned probabilities comes from a version of the model that
    never saw that text. Pass them to :func:`calibration_check`, so every
    labeled text can count toward the check instead of one small held-out set.
    """
    x = np.asarray(texts, dtype=object)
    y = _binary(labels, "labels")
    if len(x) != len(y):
        raise ValueError("texts and labels must have the same length")
    if min(y.sum(), len(y) - y.sum()) < n_folds:
        raise ValueError(f"need at least {n_folds} texts of each label for {n_folds} folds")

    model = default_model() if model is None else model
    folds = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    probabilities = cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
    return Distilled(model.fit(x, y), probabilities)
