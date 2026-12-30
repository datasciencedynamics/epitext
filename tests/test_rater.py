"""Check the labeler with fake raters, so no model or GPU is needed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from epitext import OllamaRater, OpenAIRater, label_texts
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


@pytest.fixture
def api():
    """A stand-in for an OpenAI-compatible API. `replies` sets what it returns."""
    seen, replies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers["Authorization"], body))
            answer = {"choices": [{"finish_reason": "stop", "message": {
                "content": '{"stage": "early", "pvps": 0}'}}]}
            status, reply = replies.pop(0) if replies else (200, answer)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", seen, replies
    httpd.shutdown()
    httpd.server_close()


def test_api_rater_sends_only_what_was_set_and_never_saves_the_key(api, tmp_path, monkeypatch):
    url, seen, _ = api
    monkeypatch.setenv("MY_KEY", "secret-123")
    rater = OpenAIRater("m", url, api_key_env="MY_KEY", extra={"reasoning_effort": "low"})
    file = tmp_path / "x.csv"
    label_texts(TEXTS, rater, "codebook", FIELDS, file)
    out = label_texts(TEXTS, rater, "codebook", FIELDS, file)  # resumes cleanly
    auth, body = seen[0]
    assert len(seen) == 3
    assert auth == "Bearer secret-123"
    assert "temperature" not in body and "seed" not in body
    assert body["reasoning_effort"] == "low"
    assert body["response_format"]["json_schema"]["schema"]["additionalProperties"] is False
    assert set(out["temperature"]) == {"default"}
    assert "secret-123" not in file.read_text()


def test_api_rater_waits_and_retries_when_the_server_is_busy(api, monkeypatch):
    url, seen, replies = api
    monkeypatch.setattr("epitext.rater.time.sleep", lambda seconds: None)
    replies += [(429, {}), (503, {})]
    schema = {"properties": {"pvps": {"enum": [0, 1]}}}
    assert OpenAIRater("m", url).label("codebook", "text", schema)["pvps"] == 0
    assert len(seen) == 3


def test_api_rater_stops_at_once_on_a_bad_key(api, tmp_path):
    url, seen, replies = api
    replies += [(401, {"error": "bad key"})]
    with pytest.raises(RaterUnavailable, match="401"):
        label_texts(TEXTS, OpenAIRater("m", url), "codebook", FIELDS, tmp_path / "x.csv")
    assert len(seen) == 1


def test_missing_api_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RaterUnavailable, match="OPENAI_API_KEY"):
        OpenAIRater("m")


def test_labeling_stops_after_repeated_failures(tmp_path):
    many = pd.DataFrame({"id": range(50), "text": ["same"] * 50})
    rater = FakeRater({"same": {"stage": "wrong", "pvps": 0}})
    with pytest.raises(RaterUnavailable, match="10 failures in a row"):
        label_texts(many, rater, "codebook", FIELDS, tmp_path / "x.csv")
    assert len(rater.calls) == 10
