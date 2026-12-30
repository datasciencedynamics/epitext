"""
Does Qwen repeat its own labels? Label the same posts several times with
random sampling switched on (temperature 1), using a new seed for each run.

    python examples/stability_pvps.py

The sample was shuffled when it was drawn, so the first posts are a random set.
"""

from pathlib import Path

import pandas as pd
import typer
from label_pvps import FIELDS

from epitext import OllamaRater, krippendorff_alpha, label_texts, stability


def main(
    pvps_repo: Path = typer.Option(Path("../pvps_reddit"), help="Path to pvps_reddit."),
    model: str = typer.Option("qwen3.5:9b", help="Ollama model name."),
    n_posts: int = typer.Option(300, help="Posts to label in each run."),
    n_runs: int = typer.Option(3, help="How many times to label them."),
    temperature: float = typer.Option(1.0),
    out_dir: Path = typer.Option(Path("data/labels/stability")),
):
    lab_dir = pvps_repo / "data" / "labels"
    ids = pd.read_csv(lab_dir / "label_sample_llm_opus.csv")[["id"]]
    posts = ids.merge(pd.read_csv(lab_dir / "label_sample.csv")[["id", "text"]], on="id")
    posts = posts.head(n_posts)
    codebook = (pvps_repo / "CODEBOOK.md").read_text(encoding="utf-8")

    runs = {}
    for seed in range(1, n_runs + 1):
        typer.echo(f"\nrun {seed} of {n_runs}")
        rater = OllamaRater(model, temperature=temperature, seed=seed, num_ctx=16384)
        labels = label_texts(posts, rater, codebook, FIELDS, out_dir / f"run_{seed}.csv", progress_every=100)
        runs[seed] = labels.set_index("id")

    typer.echo(f"\n{model}, {n_runs} runs at temperature {temperature}")
    for field in FIELDS:
        ratings = pd.DataFrame({seed: run[field] for seed, run in runs.items()})
        s = stability(ratings)
        try:
            alpha = f"alpha {krippendorff_alpha(ratings).value:.3f}"
        except ValueError as err:
            alpha = str(err)
        typer.echo(f"  {field:<11} same every run {s.unanimous:.1%} "
                   f"({s.ci_low:.1%} to {s.ci_high:.1%}), n = {s.n}   {alpha}")


if __name__ == "__main__":
    typer.run(main)
