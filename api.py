"""Spam Shield HTTP API.

Run:  uvicorn api:app --port 8000      Docs: http://localhost:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from spamshield import classify, load_model

MAX_CHARS = 5000

app = FastAPI(title="Spam Shield", version="1.0",
              description="Naive Bayes spam classifier trained on the UCI SMS Spam Collection.")
model = load_model()


class Message(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS, description="The message to check.")


class Word(BaseModel):
    word: str
    count: int
    weight: float = Field(description="Log-likelihood push toward spam (+) or ham (-).")


class Verdict(BaseModel):
    label: str
    spam_probability: float
    known_words: int
    top_words: list[Word]


@app.post("/classify", response_model=Verdict)
def classify_message(msg: Message) -> dict:
    return classify(model, msg.text)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "vocabulary": len(model["vocab"]), "metrics": model["metrics"]}
