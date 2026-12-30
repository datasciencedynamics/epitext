"""Check the labeler with fake raters, so no model or GPU is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from epitext import OllamaRater, label_texts
from epitext.rater import RaterUnavailable

FIELDS = {"stage": ["early", "late"], "pvps": [0, 1]}
TEXTS = pd.DataFrame({"id": ["a", "b", "c"], "text": ["day 4, sore", "still hurts", "fine"]})


class FakeRater:
    def __init__(self, answers=None, seed=1):
        self.settings = {"model": "fake", "temperature": 0.0, "seed": seed}
        self.answers = answers or {}
        self.calls = []

    def label(self, system, text, schema):
        self.calls.append(text)
        return self.answers.get(text, {"stage": "late", "pvps": 1})


def test_labels_and_settings_are_saved(tmp_path):
    out = label_texts(TEXTS, FakeRater(), "codebook", FIELDS, tmp_path / "x.csv")
    assert list(out["id"]) == ["a", "b", "c"]
    assert set(out["model"]) == {"fake"}
    assert out["prompt_hash"].nunique() == 1


def test_rerun_skips_finished_texts_and_retries_failures(tmp_path):
    file = tmp_path / "x.csv"
    bad = FakeRater({"still hurts": {"stage": "late", "pvps": 7}})  # 7 is not allowed
    assert list(label_texts(TEXTS, bad, "codebook", FIELDS, file)["id"]) == ["a", "c"]

    good = FakeRater()
    assert set(label_texts(TEXTS, good, "codebook", FIELDS, file)["id"]) == {"a", "b", "c"}
    assert good.calls == ["still hurts"]


def test_mixing_settings_or_codebooks_in_one_file_is_refused(tmp_path):
    file = tmp_path / "x.csv"
    label_texts(TEXTS, FakeRater(), "codebook", FIELDS, file)
    with pytest.raises(ValueError, match="different model"):
        label_texts(TEXTS, FakeRater(seed=2), "codebook", FIELDS, file)
    with pytest.raises(ValueError, match="different model"):
        label_texts(TEXTS, FakeRater(), "edited codebook", FIELDS, file)


def test_duplicate_ids_are_rejected(tmp_path):
    twice = pd.concat([TEXTS, TEXTS])
    with pytest.raises(ValueError, match="duplicates"):
        label_texts(twice, FakeRater(), "codebook", FIELDS, tmp_path / "x.csv")


@pytest.fixture
def server():
    """A stand-in for Ollama that records what it was asked."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._reply({"models": [{"name": "tiny:1b", "digest": "abc123def456789"}]})

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._reply({"done_reason": "stop",
                         "message": {"content": '{"stage": "early", "pvps": 0}'}})

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", requests
    httpd.shutdown()
    httpd.server_close()


def test_ollama_rater_sends_and_records_its_settings(server, tmp_path):
    url, requests = server
    rater = OllamaRater("tiny:1b", temperature=0.7, seed=5, url=url)
    file = tmp_path / "x.csv"
    label_texts(TEXTS, rater, "codebook", FIELDS, file)
    out = label_texts(TEXTS, rater, "codebook", FIELDS, file)  # resumes cleanly
    assert len(requests) == 3
    assert requests[0]["options"]["temperature"] == 0.7
    assert requests[0]["options"]["seed"] == 5
    assert set(out["model_digest"]) == {"abc123def456"}
    assert set(out["temperature"]) == {0.7}


def test_ollama_rater_refuses_texts_that_may_not_fit(server):
    rater = OllamaRater("tiny:1b", num_ctx=1000, url=server[0])
    with pytest.raises(ValueError, match="num_ctx"):
        rater.label("codebook", "x" * 5000, {})


def test_missing_model_or_server_gives_a_clear_error(server):
    with pytest.raises(RaterUnavailable, match="ollama pull"):
        OllamaRater("other:1b", url=server[0])
    with pytest.raises(RaterUnavailable, match="cannot reach"):
        OllamaRater("tiny:1b", url="http://127.0.0.1:9")
