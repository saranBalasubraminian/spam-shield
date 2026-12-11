import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spamshield import classify, load_model, tokenize  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures.json"
trained = (ROOT / "web" / "model" / "model.json").exists() and FIXTURES.exists()
needs_model = pytest.mark.skipif(not trained, reason="run python train.py first")


def test_tokenizer():
    assert tokenize("WIN a £1000 prize!! Call 09061701461 now") == [
        "win", "a", "£", "__num__", "prize", "!", "!", "call", "__longnum__", "now"]
    assert tokenize("see https://Example.com/x?a=1 or www.foo.co.uk.") == ["see", "__url__", "or", "__url__"]
    assert tokenize("I'm OK, café") == ["i", "m", "ok", "caf"]


@needs_model
def test_python_scorer_matches_sklearn():
    model, fx = load_model(), json.loads(FIXTURES.read_text(encoding="utf-8"))
    worst = max(abs(classify(model, t)["spam_probability"] - p) for t, p in zip(fx["texts"], fx["sklearn_spam_prob"]))
    assert worst < 1e-4


@needs_model
def test_metrics_recorded():
    m = load_model()["metrics"]
    assert m["unique"] == m["train"] + m["test"]
    for name in ("naive_bayes", "logistic_regression"):
        c = m[name]["confusion"]
        assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == m["test"]
        assert c["tp"] + c["fn"] == m["test_spam"]


@needs_model
def test_api_classifies():
    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    r = client.post("/classify", json={"text": "URGENT! You have WON a £900 prize. Call 09061701461 to claim"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "spam" and body["spam_probability"] > 0.9
    assert body["top_words"] and body["top_words"][0]["weight"] > 0
    r = client.post("/classify", json={"text": "Are you coming home for dinner tonight?"})
    assert r.json()["label"] == "ham"


@needs_model
@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "x" * 5001}, {"text": 123}])
def test_api_rejects_bad_input(payload):
    from fastapi.testclient import TestClient
    from api import app
    assert TestClient(app).post("/classify", json=payload).status_code == 422


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_javascript_classifier():
    """Runs tests/nb.test.js: JS tokenizer and probabilities vs scikit-learn."""
    r = subprocess.run(["node", "--test", "--test-reporter=tap", str(ROOT / "tests" / "nb.test.js")],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "# skipped 0" in r.stdout
