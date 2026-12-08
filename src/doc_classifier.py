import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TRAIN_PATH = "data/processed/final_train.jsonl"
GOLD_PATH = "data/gold/gold.jsonl"
MODEL_PATH = "models/doc_classifier.joblib"

_cache = {}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pairs(rows):
    texts, labels = [], []
    for r in rows:
        text = r.get("text") or " ".join(r.get("tokens", []))
        label = r.get("doc_type")
        if text and label:
            texts.append(text)
            labels.append(label)
    return texts, labels


def train():
    texts, labels = pairs(read_jsonl(TRAIN_PATH))
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, lowercase=True)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(vec.fit_transform(texts), labels)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"vectorizer": vec, "classifier": clf}, MODEL_PATH)
    return vec, clf


def load():
    if "m" not in _cache:
        if os.path.exists(MODEL_PATH):
            data = joblib.load(MODEL_PATH)
            _cache["m"] = (data["vectorizer"], data["classifier"])
        else:
            _cache["m"] = train()
    return _cache["m"]


def predict_doc_type(text):
    vec, clf = load()
    probs = clf.predict_proba(vec.transform([text]))[0]
    i = int(probs.argmax())
    return str(clf.classes_[i]), round(float(probs[i]), 4)


if __name__ == "__main__":
    train()
    print("saved ->", MODEL_PATH)
    texts, labels = pairs(read_jsonl(GOLD_PATH))
    if texts:
        correct = sum(predict_doc_type(t)[0] == l for t, l in zip(texts, labels))
        print(f"gold accuracy: {correct}/{len(texts)} = {correct / len(texts):.4f}")
    print(predict_doc_type("Invoice INV-2026-0045 Date: 15 March 2026 Total: EGP 48,500 Due date: 30 April 2026"))
    print(predict_doc_type("Dear Mr. Hassan, I am writing to follow up on our meeting. Best regards, Sara"))