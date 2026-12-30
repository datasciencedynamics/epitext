"""
LLM rater: label texts with a language model that follows a written codebook.

OllamaRater   one local model with fixed settings, run through Ollama
OpenAIRater   one model behind any OpenAI-compatible API, hosted or local
label_texts   label a table of texts, saving after each one so it can resume

Any object with a `settings` dict and a `label(system, text, schema)` method can
be used as a rater, so other providers can be added the same way.
"""

import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

INSTRUCTIONS = """You are an annotator for a research study.
Label ONE text at a time, following the codebook below exactly.
Label only what the author reports. Do not infer.
Return only a JSON object with these keys: {keys}.

=== CODEBOOK ===
{codebook}
=== END CODEBOOK ==="""

# English runs at roughly 3.5 to 4.5 characters per token. Assuming 3 keeps the
# length check on the safe side.
CHARS_PER_TOKEN = 3
ANSWER_TOKENS = 256


class RaterUnavailable(RuntimeError):
    """The model server cannot be used at all, so labeling should stop."""


class OllamaRater:
    """A local model served by Ollama. Texts never leave the machine.

    Parameters
    ----------
    model : str
        Name of an installed model, for example ``"qwen3.5:9b"``.
    temperature : float
        0 gives the most repeatable labels. Use a value above 0, with a
        different seed for each run, to test stability.
    seed : int
        Random seed passed to the model.
    num_ctx : int
        Context window in tokens. A text that may not fit is refused, never
        cut short.
    url : str
        Address of the Ollama server.
    timeout : int
        Seconds to wait for each answer.
    """

    def __init__(self, model, temperature=0.0, seed=1, num_ctx=8192,
                 url="http://localhost:11434", timeout=300):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.settings = {
            "model": model,
            "model_digest": self._digest(model),
            "temperature": float(temperature),
            "seed": int(seed),
            "num_ctx": int(num_ctx),
        }

    def _request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(self.url + path, data, self.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as err:
            raise ValueError(f"Ollama error {err.code}: {err.read().decode()[:200]}") from err
        except urllib.error.URLError as err:
            raise RaterUnavailable(f"cannot reach Ollama at {self.url}: {err.reason}") from err
        except TimeoutError as err:
            raise ValueError(f"no answer within {self.timeout} seconds") from err

    def _digest(self, model):
        """The exact build of the model; a name alone can be updated later."""
        name = model if ":" in model else f"{model}:latest"
        for m in self._request("/api/tags")["models"]:
            if m["name"] == name:
                return m["digest"][:12]
        raise RaterUnavailable(f"{model} is not installed; run: ollama pull {model}")

    def label(self, system, text, schema):
        s = self.settings
        if (len(system) + len(text)) / CHARS_PER_TOKEN > s["num_ctx"] - ANSWER_TOKENS:
            raise ValueError("text may not fit in the context window; raise num_ctx")
        reply = self._request("/api/chat", {
            "model": s["model"], "stream": False, "think": False, "format": schema,
            "options": {"temperature": s["temperature"], "seed": s["seed"],
                        "num_ctx": s["num_ctx"], "num_predict": ANSWER_TOKENS},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"TEXT:\n{text}"}],
        })
        if reply.get("done_reason") != "stop":
            raise ValueError(f"answer was cut off ({reply.get('done_reason')})")
        return json.loads(reply["message"]["content"])


class OpenAIRater:
    """A model behind any OpenAI-compatible API (OpenAI, vLLM, LM Studio, ...).

    Texts are sent to ``base_url``. If that is not your own machine, make sure
    you are allowed to share them, and expect to pay for each call.

    Parameters
    ----------
    model : str
        Model name, as the API expects it.
    base_url : str
        Address of the API.
    api_key_env : str
        Name of the environment variable that holds the API key. The key is
        never saved.
    temperature : float, optional
        Sent only if you set it, because some models reject it. When it is not
        set, ``"default"`` is recorded.
    seed : int, optional
        Sent only if you set it, like ``temperature``.
    extra : dict, optional
        Other request settings, for example ``{"reasoning_effort": "low"}``.
    timeout : int
        Seconds to wait for each answer.
    retries : int
        How many times to try again when the server is busy.

    Notes
    -----
    Text length is not checked here, because an API does not report its limit.
    For a local Ollama model use :class:`OllamaRater`, which refuses texts that
    may not fit.
    """

    def __init__(self, model, base_url="https://api.openai.com/v1",
                 api_key_env="OPENAI_API_KEY", temperature=None, seed=None,
                 extra=None, timeout=300, retries=5):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.timeout, self.retries = timeout, retries
        self.key = os.environ.get(api_key_env, "")
        local = any(h in base_url for h in ("://localhost", "://127.0.0.1"))
        if not self.key and not local:
            raise RaterUnavailable(f"no API key found; set the {api_key_env} environment variable")
        self.options = dict(extra or {})
        if temperature is not None:
            self.options["temperature"] = float(temperature)
        if seed is not None:
            self.options["seed"] = int(seed)
        self.settings = {
            "model": model,
            "base_url": base_url,
            "temperature": "default" if temperature is None else float(temperature),
            "seed": "default" if seed is None else int(seed),
            "extra": json.dumps(extra or {}, sort_keys=True),
        }

    def _request(self, body):
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers)
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as err:
                message = f"API error {err.code}: {err.read().decode(errors='replace')[:300]}"
                if err.code in (401, 402, 403, 404) or "insufficient_quota" in message:
                    raise RaterUnavailable(message) from err  # every text would fail
                busy = err.code == 429 or err.code >= 500
                if not busy or attempt == self.retries:
                    raise ValueError(message) from err
            except urllib.error.URLError as err:
                raise RaterUnavailable(f"cannot reach {self.url}: {err.reason}") from err
            except TimeoutError as err:
                raise ValueError(f"no answer within {self.timeout} seconds") from err
            time.sleep(2**attempt)  # the server is busy: wait 1, 2, 4, 8... seconds

    def label(self, system, text, schema):
        # Strict JSON output needs a type for every field and no extra keys.
        fields = {
            name: {"type": "string" if isinstance(f["enum"][0], str) else "integer", **f}
            for name, f in schema["properties"].items()
        }
        strict = {**schema, "properties": fields, "additionalProperties": False}
        reply = self._request({
            "model": self.settings["model"],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"TEXT:\n{text}"}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "labels", "strict": True, "schema": strict}},
            **self.options,
        })
        choice = reply["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"answer did not finish ({choice.get('finish_reason')})")
        if not choice["message"].get("content"):
            raise ValueError(f"no answer: {choice['message'].get('refusal') or 'empty reply'}")
        return json.loads(choice["message"]["content"])


def label_texts(texts, rater, codebook, fields, output_file,
                id_col="id", text_col="text", progress_every=25, max_failures=10):
    """Label every row of a DataFrame and save the labels to a CSV.

    Each label is saved as soon as it is made, with the model and settings that
    made it. Rerunning continues where the last run stopped and retries
    failures. A file made with a different model, settings, codebook or fields
    is refused, so one file always holds one rater.

    Parameters
    ----------
    texts : pandas.DataFrame
        One row per text.
    rater : OllamaRater or OpenAIRater
        The model that does the labeling.
    codebook : str
        The written definition the model follows.
    fields : dict
        The labels to fill in and their allowed values, for example
        ``{"stage": ["pre", "early", "late"], "pvps": [0, 1]}``.
    output_file : str or Path
        CSV to write.
    id_col, text_col : str
        Columns with each text's unique id and the text itself.
    progress_every : int
        Print progress after this many texts.
    max_failures : int
        Stop after this many failures in a row, since that usually means a
        wrong setting and every further call could cost money. Labels already
        made are kept.

    Returns
    -------
    pandas.DataFrame
        The contents of ``output_file``.
    """
    output_file = Path(output_file)
    if texts[id_col].duplicated().any():
        raise ValueError(f"{id_col} has duplicates; each text needs its own id")

    system = INSTRUCTIONS.format(keys=", ".join(fields), codebook=codebook)
    schema = {
        "type": "object",
        "properties": {f: {"enum": list(v)} for f, v in fields.items()},
        "required": list(fields),
    }
    prompt = system + json.dumps(schema)
    settings = {**rater.settings,
                "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:12]}
    columns = [id_col, *fields, *settings]

    done = set()
    if output_file.exists():
        old = pd.read_csv(output_file, dtype=str)
        same = list(old.columns) == columns and all(
            (old[k] == str(v)).all() for k, v in settings.items())
        if not same:
            raise ValueError(f"{output_file} was made with a different model, settings, "
                             "codebook or fields; use a new output file")
        done = set(old[id_col])

    todo = texts[~texts[id_col].astype(str).isin(done)]
    print(f"{len(done):,} already labeled, {len(todo):,} to go")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    failed = in_a_row = 0
    with open(output_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, columns)
        if f.tell() == 0:
            writer.writeheader()
        for i, (text_id, text) in enumerate(zip(todo[id_col], todo[text_col]), 1):
            try:
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("text is empty")
                answer = rater.label(system, text, schema)
                row = {name: answer[name] for name in fields}
                for name, value in row.items():
                    if value not in fields[name]:
                        raise ValueError(f"{name} = {value!r} is not an allowed value")
            except (ValueError, KeyError, TypeError) as err:
                failed += 1
                in_a_row += 1
                print(f"  {text_id} failed: {err}")
                if in_a_row >= max_failures:
                    raise RaterUnavailable(f"stopped after {in_a_row} failures in a row; "
                                           f"last error: {err}") from err
                continue
            in_a_row = 0
            writer.writerow({id_col: text_id, **row, **settings})
            f.flush()
            if i % progress_every == 0:
                print(f"  {i:,} of {len(todo):,}")

    print(f"done: {len(todo) - failed:,} labeled, {failed:,} failed -> {output_file}")
    return pd.read_csv(output_file)
