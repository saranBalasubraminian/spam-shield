"""Train and compare spam classifiers on the UCI SMS Spam Collection, then export the
Naive Bayes model for the browser and the API.

Usage:  python train.py

Writes:
  web/model/model.json   vocabulary, log probabilities, priors, threshold and test metrics
  tests/fixtures.json    held-out test messages with scikit-learn's probabilities and tokens
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB

from spamshield import tokenize

ROOT = Path(__file__).parent
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_ZIP = ROOT / "data" / "smsspamcollection.zip"
MODEL_PATH = ROOT / "web" / "model" / "model.json"
FIXTURES = ROOT / "tests" / "fixtures.json"
SEED = 42


def load_messages():
    if not DATA_ZIP.exists():
        DATA_ZIP.parent.mkdir(exist_ok=True)
        print(f"Downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            DATA_ZIP.write_bytes(r.read())
    raw = zipfile.ZipFile(DATA_ZIP).read("SMSSpamCollection").decode("utf-8")
    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        label, text = line.split("\t", 1)
        # The published file has U+FFFD where the original pound sign (£) was.
        rows.append((label, text.replace("�", "£")))
    total = len(rows)
    # Exact duplicates (mostly repeated spam campaigns) would leak between train and test.
    seen, unique = set(), []
    for label, text in rows:
        if text not in seen:
            seen.add(text)
            unique.append((label, text))
    labels = [l for l, _ in unique]
    print(f"{total} messages, {total - len(unique)} exact duplicates removed -> {len(unique)} "
          f"({labels.count('spam')} spam, {labels.count('ham')} ham)")
    return [t for _, t in unique], np.array([1 if l == "spam" else 0 for l in labels]), total


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f, 4), "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}}


def main():
    texts, y, total = load_messages()
    x_train, x_test, y_train, y_test = train_test_split(texts, y, test_size=0.2, stratify=y, random_state=SEED)

    # Vocabulary comes from the training set only; words seen in fewer than 2 training messages are dropped.
    vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, min_df=2)
    X_train, X_test = vec.fit_transform(x_train), vec.transform(x_test)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    nb = GridSearchCV(MultinomialNB(), {"alpha": [0.03, 0.1, 0.3, 1.0]}, scoring="f1", cv=cv).fit(X_train, y_train)
    lr = GridSearchCV(LogisticRegression(max_iter=5000), {"C": [0.3, 1, 3, 10, 30]}, scoring="f1", cv=cv).fit(X_train, y_train)

    nb_scores, lr_scores = scores(y_test, nb.predict(X_test)), scores(y_test, lr.predict(X_test))
    print(f"Naive Bayes (alpha={nb.best_params_['alpha']}): {nb_scores}")
    print(f"Logistic regression (C={lr.best_params_['C']}): {lr_scores}")

    model = nb.best_estimator_
    spam_i, ham_i = list(model.classes_).index(1), list(model.classes_).index(0)
    meta = {
        "vocab": vec.get_feature_names_out().tolist(),
        "log_prob": {"spam": np.round(model.feature_log_prob_[spam_i], 6).tolist(),
                     "ham": np.round(model.feature_log_prob_[ham_i], 6).tolist()},
        "log_prior": {"spam": round(float(model.class_log_prior_[spam_i]), 6),
                      "ham": round(float(model.class_log_prior_[ham_i]), 6)},
        "threshold": 0.5,
        "metrics": {
            "dataset": "UCI SMS Spam Collection",
            "messages": total, "unique": len(texts), "train": len(x_train), "test": len(x_test),
            "test_spam": int(y_test.sum()),
            "naive_bayes": {"alpha": nb.best_params_["alpha"], **nb_scores},
            "logistic_regression": {"C": lr.best_params_["C"], **lr_scores},
        },
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")

    probs = model.predict_proba(X_test)[:, spam_i]
    FIXTURES.parent.mkdir(exist_ok=True)
    FIXTURES.write_text(json.dumps({
        "texts": x_test, "labels": y_test.tolist(), "sklearn_spam_prob": [round(float(p), 9) for p in probs],
        "tokens": [tokenize(t) for t in x_test[:200]],
    }, ensure_ascii=False), encoding="utf-8")
    print(f"Exported {len(meta['vocab'])} words to {MODEL_PATH} ({MODEL_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
