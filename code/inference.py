import json
import os

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

WINDOW = 96
STEP = 64


def model_fn(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForTokenClassification.from_pretrained(model_dir)
    mdl.eval()
    return tok, mdl


def input_fn(request_body, content_type="application/json"):
    return json.loads(request_body)["words"]


def predict_fn(words, model):
    tok, mdl = model
    n = len(words)
    if n == 0:
        return []
    id2label = {int(k): v for k, v in mdl.config.id2label.items()}
    best = [(-1, "O")] * n
    start = 0
    while True:
        chunk = words[start : start + WINDOW]
        enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            ids = mdl(**enc).logits.argmax(-1)[0].tolist()
        seen = set()
        for pos, w in enumerate(enc.word_ids(0)):
            if w is None or w in seen:
                continue
            seen.add(w)
            margin = min(w, len(chunk) - 1 - w)
            g = start + w
            if margin > best[g][0]:
                best[g] = (margin, id2label[ids[pos]])
        if start + WINDOW >= n:
            break
        start += STEP
    return [b[1] for b in best]


def output_fn(prediction, accept="application/json"):
    return json.dumps({"tags": prediction})