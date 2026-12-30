"""
Command line for epitext. Each command wraps the functions of the same module.

    epitext compare     keyword rate vs. definition rate
    epitext agree       agreement between raters
    epitext stability   does one rater repeat its own labels?
    epitext label       label texts with an LLM, local or hosted
    epitext distill     train a classifier and estimate prevalence in a corpus
"""

import functools
import json
from pathlib import Path

import pandas as pd
import typer

from epitext.calibration import calibration_by_group, corpus_prevalence
from epitext.distill import distill as train
from epitext.prevalence import prevalence, prevalence_ratio
from epitext.rater import OllamaRater, OpenAIRater, RaterUnavailable, label_texts
from epitext.reliability import krippendorff_alpha, pairwise_kappa
from epitext.reliability import stability as repeat_rate

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Measure how common a clinical outcome is in free text.")

WHERE = typer.Option(None, help="Keep only matching rows, e.g. \"stratum == 'random'\".")


def clean_errors(command):
    """Show expected problems as one line instead of a traceback."""
    @functools.wraps(command)
    def wrapper(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except (ValueError, OSError, RaterUnavailable) as err:
            typer.echo(f"Error: {err}", err=True)
            raise typer.Exit(1) from err
    return wrapper


def read(path, columns, where=None):
    """Load a CSV or Parquet file, filter it, and check the columns exist."""
    df = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}; it has {', '.join(df.columns)}")
    if where:
        try:
            df = df.query(where)
        except Exception as err:
            raise ValueError(f"could not apply the filter {where!r}: {err}") from err
    if df.empty:
        raise ValueError(f"no rows left in {path}")
    return df


@app.command()
@clean_errors
def compare(
    file: Path = typer.Argument(..., help="CSV or Parquet with one row per text."),
    keyword: str = typer.Option(..., help="0/1 column: the keyword rule matched."),
    definition: str = typer.Option(..., help="0/1 column: the text meets the definition."),
    where: str = WHERE,
):
    """Compare the keyword rate with the definition rate on the same texts."""
    df = read(file, [keyword, definition], where)
    typer.echo(f"n = {len(df):,}")
    for name, col in [("keyword", keyword), ("definition", definition)]:
        p = prevalence(df[col])
        typer.echo(f"{name:<11} {p.rate:.1%} ({p.ci_low:.1%} to {p.ci_high:.1%}), {p.positives:,} texts")
    r = prevalence_ratio(df[keyword], df[definition])
    typer.echo(f"{'ratio':<11} {r.ratio:.1f} ({r.ci_low:.1f} to {r.ci_high:.1f})")


@app.command()
@clean_errors
def agree(
    file: Path = typer.Argument(..., help="CSV or Parquet with one row per text."),
    raters: str = typer.Option(..., help="Rater columns, separated by commas."),
    where: str = WHERE,
):
    """Measure agreement between two or more raters."""
    columns = [c.strip() for c in raters.split(",")]
    ratings = read(file, columns, where)[columns]
    for r in pairwise_kappa(ratings).itertuples():
        typer.echo(f"{r.rater_1} vs {r.rater_2}: kappa {r.kappa:.3f} ({r.ci_low:.3f} to {r.ci_high:.3f}), "
                   f"agreement {r.percent_agreement:.1%}, n = {r.n:,}")
    if len(columns) > 2:
        a = krippendorff_alpha(ratings)
        typer.echo(f"all raters: alpha {a.value:.3f} ({a.ci_low:.3f} to {a.ci_high:.3f}), n = {a.n:,}")


@app.command()
@clean_errors
def stability(
    files: list[Path] = typer.Argument(..., help="Two or more label files, one per run."),
    field: str = typer.Option(..., help="The label to check."),
    id_col: str = typer.Option("id"),
):
    """Check whether one rater gives the same labels when it runs again.

    Make each run with 'epitext label', using a different --seed and --output
    and a --temperature above 0.
    """
    if len(files) < 2:
        raise ValueError("give at least two label files")
    runs, seeds = {}, []
    for file in files:
        df = read(file, [id_col, field])
        if df[id_col].duplicated().any():
            raise ValueError(f"{file} has the same {id_col} more than once")
        runs[str(file)] = df.set_index(id_col)[field]
        seeds += df["seed"].astype(str).unique().tolist() if "seed" in df else []
    if len(set(seeds)) < len(seeds) and "default" not in seeds:
        raise ValueError("two of these files used the same seed, so they are not separate runs")
    ratings = pd.DataFrame(runs)
    s = repeat_rate(ratings)
    typer.echo(f"{field}: same label in all {s.runs} runs for {s.unanimous:.1%} of texts "
               f"({s.ci_low:.1%} to {s.ci_high:.1%}), n = {s.n:,}")
    a = krippendorff_alpha(ratings)
    typer.echo(f"alpha {a.value:.3f} ({a.ci_low:.3f} to {a.ci_high:.3f})")


@app.command()
@clean_errors
def label(
    file: Path = typer.Argument(..., help="CSV or Parquet with one row per text."),
    codebook: Path = typer.Option(..., help="Text or Markdown file with the definition."),
    fields: Path = typer.Option(..., help='JSON file of labels and values, e.g. {"pvps": [0, 1]}.'),
    output: Path = typer.Option(..., help="CSV to write; rerun to continue."),
    model: str = typer.Option("qwen3.5:9b", help="Model name."),
    temperature: float = typer.Option(None, help="Default: 0 for Ollama, the model's own for an API."),
    seed: int = typer.Option(None, help="Default: 1 for Ollama, not sent to an API."),
    num_ctx: int = typer.Option(8192, help="Context window in tokens (Ollama only)."),
    base_url: str = typer.Option(None, help="Use this OpenAI-compatible API instead of Ollama."),
    api_key_env: str = typer.Option("OPENAI_API_KEY", help="Environment variable with the API key."),
    extra: str = typer.Option(None, help='More API settings as JSON, e.g. {"reasoning_effort": "low"}.'),
    id_col: str = typer.Option("id"),
    text_col: str = typer.Option("text"),
):
    """Label texts with an LLM that follows your codebook.

    Runs on your own computer through Ollama, unless you give --base-url. With
    --base-url, every text is sent to that address.
    """
    df = read(file, [id_col, text_col])
    if base_url:
        rater = OpenAIRater(model, base_url, api_key_env, temperature, seed,
                            json.loads(extra) if extra else None)
    else:
        rater = OllamaRater(model, 0.0 if temperature is None else temperature,
                            1 if seed is None else seed, num_ctx)
    label_texts(df, rater, codebook.read_text(encoding="utf-8"),
                json.loads(fields.read_text(encoding="utf-8")), output, id_col, text_col)


@app.command()
@clean_errors
def distill(
    file: Path = typer.Argument(..., help="CSV or Parquet of labeled texts."),
    label_col: str = typer.Option(..., help="0/1 column with the LLM labels."),
    corpus: Path = typer.Option(None, help="CSV or Parquet of every text to score."),
    output: Path = typer.Option(None, help="Where to save the corpus probabilities."),
    check_where: str = typer.Option(None, help="Which labeled rows are a random sample of the corpus."),
    group_col: str = typer.Option(None, help="Also check calibration within these groups."),
    text_col: str = typer.Option("text"),
):
    """Train a classifier on the labels and estimate prevalence in a corpus.

    The calibration check and the corrected estimate need a random sample of
    the corpus. If some rows were picked to find more positives, use
    --check-where to keep only the random ones.
    """
    if output and not corpus:
        raise ValueError("--output needs --corpus")
    df = read(file, [text_col, label_col] + ([group_col] if group_col else []))
    result = train(df[text_col], df[label_col])
    df["probability"] = result.probabilities
    checked = df
    if check_where:
        try:
            checked = df.query(check_where)
        except Exception as err:
            raise ValueError(f"could not apply the filter {check_where!r}: {err}") from err

    typer.echo("Calibration (mean probability minus label rate)")
    groups = checked[group_col] if group_col else ["all"] * len(checked)
    table = calibration_by_group(checked[label_col], checked["probability"], groups)
    for r in table.itertuples() if group_col else table.head(1).itertuples():
        interval = ("too few texts for an interval" if pd.isna(r.diff_ci_low)
                    else f"{r.diff_ci_low:+.1%} to {r.diff_ci_high:+.1%}")
        typer.echo(f"  {r.group}: n = {r.n:,}, label {r.label_rate:.1%}, mean p "
                   f"{r.mean_probability:.1%}, difference {r.difference:+.1%} ({interval})")

    if corpus:
        texts = read(corpus, [text_col])
        texts["probability"] = result.model.predict_proba(texts[text_col].fillna(""))[:, 1]
        c = corpus_prevalence(texts["probability"], checked[label_col], checked["probability"])
        typer.echo(f"\nCorpus, {c.n_corpus:,} texts\n  mean probability {c.mean_probability:.1%}\n"
                   f"  corrected {c.adjusted:.1%} ({c.ci_low:.1%} to {c.ci_high:.1%})")
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            save = texts.drop(columns=text_col)
            if output.suffix == ".parquet":
                save.to_parquet(output, index=False)
            else:
                save.to_csv(output, index=False)
            typer.echo(f"  saved -> {output}")


if __name__ == "__main__":
    app()
