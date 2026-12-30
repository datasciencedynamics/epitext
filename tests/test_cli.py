"""Run each command the way a user would."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from epitext.cli import app

LABELS = str(Path(__file__).parent / "fixtures" / "labels.csv")
RANDOM = "stratum == 'random' and subreddit == 'Vasectomy'"


def run(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def test_compare_prints_the_published_numbers():
    out = run("compare", LABELS, "--keyword", "kw_pain", "--definition", "pvps_a", "--where", RANDOM)
    assert out.exit_code == 0
    assert "48.6%" in out.output
    assert "4.6% (3.3% to 6.5%), 32 texts" in out.output
    assert "10.5 (7.8 to 15.3)" in out.output


def test_agree_prints_kappa():
    out = run("agree", LABELS, "--raters", "pvps_a,pvps_b")
    assert out.exit_code == 0
    assert "kappa 0.942" in out.output and "n = 900" in out.output


def test_distill_scores_a_corpus(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    texts = [f"{'pain for years' if v else 'feeling fine'} {rng.integers(50)}" for v in y]
    pd.DataFrame({"text": texts, "y": y}).to_csv(tmp_path / "labeled.csv", index=False)
    pd.DataFrame({"id": range(200), "text": texts}).to_csv(tmp_path / "corpus.csv", index=False)
    out = run("distill", tmp_path / "labeled.csv", "--label-col", "y",
              "--corpus", tmp_path / "corpus.csv", "--output", tmp_path / "scores.csv")
    assert out.exit_code == 0, out.output
    assert "corrected" in out.output
    assert list(pd.read_csv(tmp_path / "scores.csv").columns) == ["id", "probability"]


@pytest.mark.parametrize("args", [
    ("agree", LABELS, "--raters", "pvps_a,nope"),
    ("agree", "missing.csv", "--raters", "a,b"),
    ("compare", LABELS, "--keyword", "kw_pain", "--definition", "pvps_a", "--where", "bad ("),
])
def test_mistakes_give_one_clear_line(args):
    out = run(*args)
    assert out.exit_code == 1
    assert "Error:" in out.output
    assert "Traceback" not in out.output


def test_stability_compares_runs(tmp_path):
    for seed, labels in enumerate([[1, 0, 0, 1], [1, 0, 1, 1], [1, 0, 0, 1]], 1):
        pd.DataFrame({"id": list("abcd"), "y": labels, "seed": seed}).to_csv(
            tmp_path / f"{seed}.csv", index=False)
    files = [tmp_path / f"{n}.csv" for n in (1, 2, 3)]
    out = run("stability", *files, "--field", "y")
    assert out.exit_code == 0, out.output
    assert "all 3 runs for 75.0%" in out.output and "n = 4" in out.output

    out = run("stability", files[0], files[0], "--field", "y")
    assert out.exit_code == 1
    (tmp_path / "copy.csv").write_text(files[0].read_text())
    out = run("stability", files[0], tmp_path / "copy.csv", "--field", "y")
    assert out.exit_code == 1 and "same seed" in out.output
