"""
Label the pvps_reddit posts with a local model and compare it with the two
Claude raters. Uses the 900 posts that both Claude models labeled.

Run from the repo root with Ollama running:
    python examples/label_pvps.py --limit 20
    python examples/label_pvps.py
"""

from pathlib import Path

import pandas as pd
import typer

from epitext import OllamaRater, kappa, label_texts

FIELDS = {
    "stage": ["pre", "early", "late", "reversal", "other"],
    "pvps": [0, 1],
    "regret": [0, 1],
    "secondhand": [0, 1],
}


def main(
    pvps_repo: Path = typer.Option(Path("../pvps_reddit"), help="Path to pvps_reddit."),
    model: str = typer.Option("qwen3.5:9b", help="Ollama model name."),
    output_file: Path = typer.Option(Path("data/labels/qwen.csv")),
    limit: int = typer.Option(0, help="Label only the first N posts (0 = all)."),
):
    """Label the posts, then print kappa against each Claude rater."""
    lab_dir = pvps_repo / "data" / "labels"
    opus = pd.read_csv(lab_dir / "label_sample_llm_opus.csv")
    sonnet = pd.read_csv(lab_dir / "label_sample_llm.csv")
    posts = opus[["id"]].merge(pd.read_csv(lab_dir / "label_sample.csv")[["id", "text"]], on="id")
    if limit:
        posts = posts.head(limit)

    codebook = (pvps_repo / "CODEBOOK.md").read_text(encoding="utf-8")
    local = label_texts(posts, OllamaRater(model, num_ctx=16384), codebook, FIELDS, output_file)

    for name, other in [("Sonnet", sonnet), ("Opus", opus)]:
        both = local.merge(other, on="id")
        typer.echo(f"\n{model} vs {name}, n = {len(both)}")
        for field in FIELDS:
            try:
                k = kappa(both[field], both[f"llm_{field}"])
            except ValueError as err:  # e.g. no variation in a very small sample
                typer.echo(f"  {field:<11} {err}")
                continue
            typer.echo(f"  {field:<11} kappa {k.value:.3f} ({k.ci_low:.3f} to {k.ci_high:.3f})"
                       f"   agreement {k.percent_agreement:.1%}")


if __name__ == "__main__":
    typer.run(main)
