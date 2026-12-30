"""
Build the test fixture from the stored pvps_reddit outputs.

Reads labels and predictions from a local pvps_reddit checkout and writes two
small CSVs next to this script. Post text, LLM reasons and Reddit post ids are
all left out, so no row can be linked back to a post.

Run from the repo root with textprev_venv active:
    python tests/fixtures/make_fixture.py --pvps-repo ../pvps_reddit
"""

from pathlib import Path

import pandas as pd
import typer
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = Path(__file__).resolve().parent
FIELDS = ["pvps", "stage", "regret", "secondhand"]


def main(pvps_repo: Path = typer.Option(..., help="Path to pvps_reddit.")):
    """Write labels.csv and test_predictions.csv."""
    lab_dir = pvps_repo / "data" / "labels"
    llm_cols = ["id"] + [f"llm_{f}" for f in FIELDS]

    # ---- 1. load the stored outputs ------------------------------------------
    sample = pd.read_csv(lab_dir / "label_sample.csv")[["id", "subreddit", "stratum"]]
    kw = pd.read_csv(lab_dir / "label_sample_keyword.csv")[
        ["id", "kw_pain", "kw_pain_dur"]
    ]
    rater_a = pd.read_csv(lab_dir / "label_sample_llm.csv")[llm_cols]
    rater_b = pd.read_csv(lab_dir / "label_sample_llm_opus.csv")[llm_cols]
    held_out = set(pd.read_csv(lab_dir / "human_subset.csv")["id"])
    scored = pd.read_parquet(pvps_repo / "data" / "processed" / "posts_scored.parquet")
    preds = pd.read_csv(pvps_repo / "models" / "eval" / "pvps" / "test_predictions.csv")

    # ---- 2. one row per sampled post, in the sample's order ------------------
    # The bootstrap depends on row order. The kappa bootstrap ran in rater A's
    # file order, so that position is kept in its own column.
    a = rater_a.rename(columns={f"llm_{f}": f"{f}_a" for f in FIELDS})
    a["order_a"] = range(len(a))
    b = rater_b.rename(columns={f"llm_{f}": f"{f}_b" for f in FIELDS})
    labels = (
        sample.merge(kw, on="id", how="left", validate="1:1")
        .merge(a, on="id", how="left", validate="1:1")
        .merge(b, on="id", how="left", validate="1:1")
        .merge(scored[["id", "p_pvps"]], on="id", how="left", validate="1:1")
    )
    labels["held_out"] = labels["id"].isin(held_out).astype(int)
    for col in ["pvps_b", "regret_b", "secondhand_b"]:
        labels[col] = labels[col].astype("Int64")  # blank where B did not label

    # ---- 3. drop the ids and save --------------------------------------------
    labels = labels.drop(columns="id")
    preds = preds.drop(columns="id")
    labels.to_csv(HERE / "labels.csv", index=False)
    preds.to_csv(HERE / "test_predictions.csv", index=False)

    # ---- 4. print the headline numbers to compare with the paper -------------
    vas = labels[(labels["stratum"] == "random") & (labels["subreddit"] == "Vasectomy")]
    typer.echo(
        f"labels.csv: {len(labels):,} rows   test_predictions.csv: {len(preds)} rows"
    )
    typer.echo(f"\nr/Vasectomy random stratum, n = {len(vas)}")
    for col, name in [
        ("kw_pain", "any pain term"),
        ("kw_pain_dur", "pain + duration"),
        ("pvps_a", "codebook"),
    ]:
        typer.echo(f"  {name:<16} {vas[col].mean():.1%}")

    both = labels.dropna(subset=["pvps_b"])
    kappa = cohen_kappa_score(both["pvps_a"].astype(int), both["pvps_b"].astype(int))
    typer.echo(f"\nPVPS kappa {kappa:.3f}, n = {len(both)}")

    typer.echo("\ntest AUC")
    for col in [c for c in preds.columns if c.startswith("p_")]:
        typer.echo(f"  {col:<16} {roc_auc_score(preds['pvps'], preds[col]):.3f}")

    typer.echo("\nheld-out calibration (random stratum)")
    held = labels[(labels["stratum"] == "random") & (labels["held_out"] == 1)]
    for sub, g in held.groupby("subreddit"):
        typer.echo(
            f"  r/{sub}: n = {len(g)}, positives = {int(g['pvps_a'].sum())}, "
            f"label {g['pvps_a'].mean():.1%}, mean p {g['p_pvps'].mean():.1%}"
        )


if __name__ == "__main__":
    typer.run(main)
