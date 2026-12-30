"""
Train a quick text classifier on the Sonnet labels, check its calibration by
group, and estimate PVPS prevalence across the full archive.

    python examples/distill_pvps.py
"""

from pathlib import Path

import pandas as pd
import typer

from epitext import calibration_by_group, corpus_prevalence, distill

# Stories copied from other sites: "Name: ... https://source"
REPOST = r"(?s)^[^:]{2,40}: .*https?://|Storycodes:"


def add_group(df):
    """Subreddit, with reposted stories split out."""
    kind = df["text"].fillna("").str.contains(REPOST).map({True: "repost", False: "original"})
    return df.assign(group=df["subreddit"] + ", " + kind)


def main(pvps_repo: Path = typer.Option(Path("../pvps_reddit"), help="Path to pvps_reddit.")):
    lab_dir = pvps_repo / "data" / "labels"

    # ---- 1. train on all 1,500 labeled posts ---------------------------------
    df = pd.read_csv(lab_dir / "label_sample.csv")[["id", "subreddit", "stratum", "text"]]
    df = df.merge(pd.read_csv(lab_dir / "label_sample_llm.csv")[["id", "llm_pvps"]], on="id")
    df = add_group(df)
    result = distill(df["text"], df["llm_pvps"])
    df["p"] = result.probabilities

    # ---- 2. check calibration on the random stratum, by group ----------------
    random = df[df["stratum"] == "random"]
    table = calibration_by_group(random["llm_pvps"], random["p"], random["group"])
    typer.echo("Calibration on randomly sampled posts (mean p minus label rate)")
    for r in table.itertuples():
        typer.echo(f"  {r.group:<28} n = {r.n:<4} positives = {r.positives:<3} "
                   f"label {r.label_rate:.1%}  mean p {r.mean_probability:.1%}  "
                   f"difference {r.difference:+.1%} ({r.diff_ci_low:+.1%} to {r.diff_ci_high:+.1%})")

    # ---- 3. score the full archive -------------------------------------------
    posts = add_group(pd.read_parquet(pvps_repo / "data" / "processed" / "posts.parquet"))
    posts["p"] = result.model.predict_proba(posts["text"])[:, 1]
    typer.echo("\nPVPS prevalence across the full archive")
    for group, g in posts.groupby("group"):
        checked = random[random["group"] == group]
        if len(checked) < 30:
            typer.echo(f"  {group:<28} only {len(checked)} labeled random posts, too few to correct")
            continue
        c = corpus_prevalence(g["p"], checked["llm_pvps"], checked["p"])
        typer.echo(f"  {group:<28} {c.n_corpus:,} posts  mean p {c.mean_probability:.1%}  "
                   f"adjusted {c.adjusted:.1%} ({c.ci_low:.1%} to {c.ci_high:.1%})")


if __name__ == "__main__":
    typer.run(main)
