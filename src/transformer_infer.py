import sys

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

sys.path.insert(0, "src")
import bio

MODEL_DIR = "outputs/distilbert-aug-v2/model"
WINDOW = 96
STEP = 64

_cache = {}


def load_model(model_dir=MODEL_DIR):
    if model_dir not in _cache:
        tok = AutoTokenizer.from_pretrained(model_dir)
        mdl = AutoModelForTokenClassification.from_pretrained(model_dir)
        mdl.eval()
        _cache[model_dir] = (tok, mdl)
    return _cache[model_dir]


def predict_tags(words, tok, mdl):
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


def extract_entities_trained(text, model_dir=MODEL_DIR):
    tok, mdl = load_model(model_dir)
    toks = bio.tokenize(text)
    words = [t[0] for t in toks]
    offsets = [[t[1], t[2]] for t in toks]
    tags = predict_tags(words, tok, mdl)
    spans = bio.bio_to_spans(text, offsets, tags)
    return [
        {"text": s["text"], "label": s["label"], "start": s["start"], "end": s["end"], "source": "distilbert_aug_v2"}
        for s in spans
    ]


if __name__ == "__main__":
    sample = (
        "Invoice INV-2026-0045\n"
        "Date: 15 March 2026\n"
        "Supplier: Nile Delta Packaging LLC, Cairo\n"
        "Bill to: Rania Gaber\n"
        "Item: Dell XPS 15 laptop"
    )
    for e in extract_entities_trained(sample):
        print(e)