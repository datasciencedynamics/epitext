"""
Label withdrawal symptoms in antidepressant reviews with a local LLM, then
compare the LLM and two keyword rules with labels made by people.

    python examples/psytar/run.py
"""

from pathlib import Path

import pandas as pd
import typer

from epitext import OllamaRater, accuracy, kappa, label_texts, prevalence, prevalence_ratio

HERE = Path(__file__).resolve().parent
FIELDS = {"withdrawal": [0, 1]}

# Keyword rules, fixed before any results were seen
NARROW = r"(?i)\bwithdr[ae]w"
BROAD = (r"(?i)\b(?:withdr[ae]w|discontinu|wean|taper|brain[- ]?zap|"
         r"(?:coming|going) off|quit(?:s|ting)?\b)")


def load(file):
    """One row per review: its text, the human label and both keyword flags."""
    reviews = pd.read_excel(file, sheet_name="Sample", dtype={"drug_id": str})
    sentences = pd.read_excel(file, sheet_name="Sentence_Labeling", dtype={"drug_id": str})
    sentences = sentences.dropna(subset=["drug_id"])
    human = (sentences["WD"] == 1).groupby(sentences["drug_id"]).any().astype(int)

    parts = reviews[["side-effect", "comment"]].fillna("").astype(str)
    df = pd.DataFrame({
        "id": reviews["drug_id"],
        "text": "Side effects: " + parts["side-effect"] + "\nComments: " + parts["comment"],
    })
    df["human"] = df["id"].map(human)
    if df["human"].isna().any():
        raise ValueError("some reviews have no human labels")
    df["human"] = df["human"].astype(int)
    df["narrow"] = df["text"].str.contains(NARROW).astype(int)
    df["broad"] = df["text"].str.contains(BROAD).astype(int)
    return df


def show(p):
    return f"{p.rate:.1%} ({p.ci_low:.1%} to {p.ci_high:.1%})"


def main(
    data_dir: Path = typer.Option(Path("data/psytar"), help="Folder with PsyTAR_dataset.xlsx."),
    model: str = typer.Option("qwen3.5:9b", help="Ollama model name."),
    limit: int = typer.Option(0, help="Label only the first N reviews (0 = all)."),
):
    files = sorted(data_dir.rglob("PsyTAR*.xlsx"))
    if not files:
        raise typer.BadParameter(f"no PsyTAR*.xlsx in {data_dir}; see examples/psytar/README.md")
    df = load(files[0])
    if limit:
        df = df.head(limit)

    # ---- 1. label with the local model (saves as it goes) --------------------
    codebook = (HERE / "codebook.md").read_text(encoding="utf-8")
    labels = label_texts(df, OllamaRater(model), codebook, FIELDS, data_dir / "llm_labels.csv")
    df = df.merge(labels[["id", "withdrawal"]].rename(columns={"withdrawal": "llm"}), on="id")
    if limit:
        typer.echo("\nTrial run finished. Run again without --limit for the results.")
        return

    # ---- 2. prevalence under each way of counting ----------------------------
    typer.echo(f"\nReviews reporting withdrawal symptoms, n = {len(df)}")
    names = {"human": "human labels", "llm": "LLM", "narrow": "keyword, narrow", "broad": "keyword, broad"}
    for col, name in names.items():
        typer.echo(f"  {name:<16} {show(prevalence(df[col]))}")
    for col in ("llm", "narrow", "broad"):
        r = prevalence_ratio(df[col], df["human"])
        typer.echo(f"  {names[col]} / human: {r.ratio:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f})")

    # ---- 3. are the labels correct? ------------------------------------------
    typer.echo("\nAgainst the human labels")
    for col in ("llm", "narrow", "broad"):
        a, k = accuracy(df[col], df["human"]), kappa(df[col], df["human"])
        typer.echo(f"  {names[col]}\n    sensitivity {show(a.sensitivity)}\n"
                   f"    specificity {show(a.specificity)}\n    PPV         {show(a.ppv)}\n"
                   f"    kappa       {k.value:.3f} ({k.ci_low:.3f} to {k.ci_high:.3f})")

    differs = df[df["llm"] != df["human"]]
    differs.to_csv(data_dir / "disagreements.csv", index=False)
    typer.echo(f"\nLLM only: {(differs['llm'] == 1).sum()}, human only: {(differs['human'] == 1).sum()}"
               f"  -> {data_dir / 'disagreements.csv'} (keep private)")


if __name__ == "__main__":
    typer.run(main)
