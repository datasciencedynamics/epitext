"""
Compare Qwen with the two Claude raters on the 900 posts all three labeled.

    python examples/compare_raters.py

Prints the PVPS rate under each rater, overall agreement, and the direction of
the disagreements. Saves the posts where Qwen differs from both Claude raters.
"""

from pathlib import Path

import pandas as pd
import typer

from epitext import krippendorff_alpha, prevalence, prevalence_ratio

RATERS = ["sonnet", "opus", "qwen"]


def main(
    pvps_repo: Path = typer.Option(Path("../pvps_reddit"), help="Path to pvps_reddit."),
    qwen_file: Path = typer.Option(Path("data/labels/qwen.csv")),
    out_file: Path = typer.Option(Path("data/labels/qwen_disagreements.csv")),
):
    lab_dir = pvps_repo / "data" / "labels"

    # ---- 1. one row per post, one PVPS column per rater ----------------------
    df = pd.read_csv(lab_dir / "label_sample.csv")[["id", "subreddit", "stratum", "text"]]
    df = df.merge(pd.read_csv(lab_dir / "label_sample_keyword.csv")[["id", "kw_pain"]], on="id")
    files = {"sonnet": lab_dir / "label_sample_llm.csv",
             "opus": lab_dir / "label_sample_llm_opus.csv", "qwen": qwen_file}
    for rater in RATERS:
        labels = pd.read_csv(files[rater]).rename(columns={"llm_pvps": "pvps"})
        df = df.merge(labels[["id", "pvps"]].rename(columns={"pvps": rater}), on="id")

    # ---- 2. does the headline rate depend on the rater? ----------------------
    vas = df[(df["stratum"] == "random") & (df["subreddit"] == "Vasectomy")]
    typer.echo(f"r/Vasectomy random posts labeled by all three, n = {len(vas)}")
    kw = prevalence(vas["kw_pain"])
    typer.echo(f"  any pain term {kw.rate:.1%}")
    for rater in RATERS:
        p = prevalence(vas[rater])
        r = prevalence_ratio(vas["kw_pain"], vas[rater])
        typer.echo(f"  {rater:<7} {p.rate:.1%} ({p.ci_low:.1%} to {p.ci_high:.1%}), "
                   f"{p.positives} posts   ratio {r.ratio:.1f} ({r.ci_low:.1f} to {r.ci_high:.1f})")

    # ---- 3. agreement across all three ---------------------------------------
    a = krippendorff_alpha(df[RATERS])
    typer.echo(f"\nPVPS alpha, three raters, n = {a.n}: "
               f"{a.value:.3f} ({a.ci_low:.3f} to {a.ci_high:.3f})")

    # ---- 4. which way does Qwen differ? --------------------------------------
    differs = df[(df["sonnet"] == df["opus"]) & (df["qwen"] != df["sonnet"])]
    typer.echo(f"\nQwen differs from both Claude raters on {len(differs)} posts:")
    typer.echo(f"  Qwen says PVPS, Claude says no: {(differs['qwen'] == 1).sum()}")
    typer.echo(f"  Claude says PVPS, Qwen says no: {(differs['qwen'] == 0).sum()}")
    differs.to_csv(out_file, index=False)
    typer.echo(f"  saved -> {out_file}")


if __name__ == "__main__":
    typer.run(main)
