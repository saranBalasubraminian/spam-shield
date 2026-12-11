# Spam Shield

A spam detector for text messages that shows **exactly which words** made a message look like spam. Paste a message and every word lights up pink (pushes toward spam) or blue (pushes toward safe), with a threat meter and a ranked list of the strongest words. It runs entirely in your browser, and there is also a small HTTP API.

**[▶ Play it live](https://saranbalasubraminian.github.io/spam-shield/)**

![Spam Shield screenshot](docs/screenshot.png)

## Results

Trained on the UCI SMS Spam Collection. After removing exact duplicates, the 5,171 unique messages were split 80/20 (stratified, fixed seed). These numbers are from the **1,035 held-out test messages (131 spam)** the models never saw during training or tuning:

| | Naive Bayes (used in the app) | Logistic regression |
| --- | --- | --- |
| Accuracy | 98.5% | 98.9% |
| Spam precision | 94.6% | 99.2% |
| Spam recall | 93.1% | 92.4% |
| Spam F1 | 93.8% | 95.7% |
| False alarms (safe messages flagged) | 7 | 1 |
| Missed spam | 9 | 10 |

Logistic regression is more accurate here, mainly because it raises fewer false alarms. The app uses Naive Bayes because its decision is a plain sum of per-word scores, so every word's effect can be shown honestly, and the whole model (3,169 words, 91 KB) runs in the browser. Both models use the same features. Hyperparameters (Naive Bayes smoothing, logistic regression C) were chosen by 5-fold cross-validation on the training set only.

## How it works

1. **Tokenizer** (`spamshield.py`, mirrored in `web/nb.js`). It lower-cases the text, turns links into one `link` token, turns numbers of 5+ digits (phone numbers and short codes, a strong spam signal) into one `long number` token and shorter numbers into a `number` token, and keeps `£ $ € !` as tokens. It is written by hand and uses only ASCII rules, so Python and JavaScript split text identically.
2. **Naive Bayes** (multinomial). Each known word adds `log P(word | spam) − log P(word | safe)` to the score. That number is the word's push, and it is exactly what the highlighting and the word bars show.
3. **Export.** `train.py` writes the vocabulary, log probabilities and priors to `web/model/model.json`. The browser (`web/nb.js`) and the API (`api.py`) both score from that file.
4. **Proof that it's the same model.** Tests check that the JavaScript tokenizer matches Python, and that the JavaScript probabilities match scikit-learn on all 1,035 test messages (largest difference 5.8 × 10⁻⁷). They also check that the JavaScript verdicts reproduce the reported confusion matrix exactly.

## Limitations

- **SMS only.** The training data is English text messages, mostly from the UK and Singapore around 2010. It was not trained on email: I didn't find a public email spam dataset with a clear license, so I left email out rather than overstate the model. Long emails and modern scam styles may score differently.
- **English only.** Words it has never seen are ignored, so a message in another language is judged on very little.
- **Style, not intent.** It flags messages that are *written* like spam (prizes, "call now", phone numbers). A friendly-sounding scam can slip through, and an excited real message can be flagged.

## Run it

```bash
cd web
python -m http.server 8000      # then open http://localhost:8000
```

API:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn api:app --port 8001     # docs at http://localhost:8001/docs
```

```bash
curl -X POST localhost:8001/classify -H "Content-Type: application/json" -d "{\"text\": \"WINNER! Call 09061701461 to claim your prize\"}"
# -> {"label":"spam","spam_probability":0.99...,"known_words":8,"top_words":[{"word":"claim","count":1,"weight":9.1}, ...]}
```

`POST /classify` accepts `{"text": ...}` of 1 to 5,000 characters and rejects anything else with status 422.

## Retrain and test

```bash
python train.py          # downloads the dataset into data/ (not committed), trains, compares, exports
python -m pytest -q      # Python tests + the JavaScript tests (needs Node.js)
```

## Project layout

```
spamshield.py        tokenizer + Naive Bayes scoring (used by the API)
train.py             data loading, dedupe, split, NB vs LR comparison, export
api.py               FastAPI service
web/                 the static app (index.html, app.js, nb.js, style.css, model/model.json)
tests/               Python tests, JavaScript parity tests, held-out test fixtures
```

## Data and credits

- **Dataset:** SMS Spam Collection, Tiago A. Almeida and José María Gómez Hidalgo, UCI Machine Learning Repository, https://doi.org/10.24432/C5CC84. Licensed under CC BY 4.0. In the published file the pound sign appears as the Unicode replacement character, so `train.py` restores it to `£`. `tests/fixtures.json` contains the held-out test messages from this dataset.
- **Font:** Press Start 2P by CodeMan38, SIL Open Font License (`web/fonts/OFL.txt`).
