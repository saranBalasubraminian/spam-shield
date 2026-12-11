"""Spam Shield core: the tokenizer and the Naive Bayes scorer used by the API.

web/nb.js implements exactly the same tokenizer and scoring in JavaScript, and the tests
check that both give the same tokens and probabilities as scikit-learn.
"""
import json
import math
import re
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "web" / "model" / "model.json"

# ASCII-only rules so Python and JavaScript behave identically.
_UPPER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_URL = re.compile(r"(?:https?://|www\.)[!-~]+")
_TOKEN = re.compile(r"__url__|[a-z0-9]+|[£$€!]")
_DIGITS = re.compile(r"[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case ASCII letters, collapse URLs and numbers, keep currency signs and '!'.

    Long numbers (5+ digits) are usually phone numbers or short codes, a strong spam signal,
    so they share one token; shorter plain numbers share another.
    """
    text = _URL.sub(" __url__ ", text.translate(_UPPER))
    out = []
    for tok in _TOKEN.findall(text):
        if _DIGITS.fullmatch(tok):
            tok = "__longnum__" if len(tok) >= 5 else "__num__"
        out.append(tok)
    return out


def load_model(path: Path = MODEL_PATH) -> dict:
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    model["index"] = {w: i for i, w in enumerate(model["vocab"])}
    return model


def classify(model: dict, text: str, top: int = 8) -> dict:
    """Spam probability plus each known word's push toward spam (+) or ham (-)."""
    index, spam_lp, ham_lp = model["index"], model["log_prob"]["spam"], model["log_prob"]["ham"]
    counts: dict[str, int] = {}
    for tok in tokenize(text):
        if tok in index:
            counts[tok] = counts.get(tok, 0) + 1
    s, h = model["log_prior"]["spam"], model["log_prior"]["ham"]
    words = []
    for tok, n in counts.items():
        i = index[tok]
        s += n * spam_lp[i]
        h += n * ham_lp[i]
        words.append({"word": tok, "count": n, "weight": round(n * (spam_lp[i] - ham_lp[i]), 4)})
    # P(spam) = 1 / (1 + e^(h - s)), computed without overflow.
    d = h - s
    p = 1 / (1 + math.exp(d)) if d < 0 else math.exp(-d) / (1 + math.exp(-d))
    words.sort(key=lambda w: abs(w["weight"]), reverse=True)
    return {
        "label": "spam" if p >= model["threshold"] else "ham",
        "spam_probability": p,
        "known_words": len(counts),
        "top_words": words[:top],
    }
