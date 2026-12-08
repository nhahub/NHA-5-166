import csv
import hashlib
import json
import os
from collections import Counter, defaultdict

import joblib
import spacy
from gliner import GLiNER

from gold import CORE_LABELS
from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr, core_only
from train_crf import doc_to_features, extract_spans_from_tags
from error_analysis import categorize, text_of, CATEGORIES
from regex_rules import predict_core_tags, REF_PATTERN
from spacy_baseline import predict_tags_for_row
from zero_shot_extractor import DEFAULT_THRESHOLD, WORDINGS, load_thresholds, spans_to_tags
from zero_shot_ocr import grounded, norm
from comprehend_ocr import project

MODELS = ["rules", "spacy", "crf", "zero_shot", "comprehend"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_spans(tokens, tags):
    return {s for s in extract_spans_from_tags(tokens, tags) if s[0] in CORE_LABELS}


def zero_shot_tags(model, prep, raw_text, doc_type, thresholds):
    wordings = WORDINGS[doc_type]
    raw = model.predict_entities(prep["text"], list(wordings), threshold=0.1)
    kept = []
    for r in raw:
        core = wordings[r["label"]]
        if r["score"] < thresholds.get(core, DEFAULT_THRESHOLD):
            continue
        if norm(r["text"]) and grounded(r["text"], raw_text):
            kept.append({"text": r["text"], "label": core, "start": r["start"], "end": r["end"]})
    return core_only(spans_to_tags(prep["offsets"], kept))


def load_comprehend_cache(test, preps):
    fp = hashlib.sha256(
        json.dumps([preps[r["id"]]["tokens"] for r in test], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    path = f"reports/comprehend_cache/ocr_{fp}.json"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Comprehend OCR cache not found: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def comprehend_tags(chunks, prep):
    tags = ["O"] * len(prep["tokens"])
    for ch in chunks:
        project(prep["tokens"], ch["start"], ch["end"], ch["entities"], tags)
    for i, tok in enumerate(prep["tokens"]):
        if REF_PATTERN.fullmatch(tok.strip()):
            tags[i] = "B-REF"
    return core_only(tags)


def main():
    rows = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}
    preps = {r["id"]: preprocess(ocr[r["id"]]["ocr_text"]) for r in rows}

    cached = load_comprehend_cache(rows, preps)
    crf = joblib.load("models/crf_model.joblib")
    nlp = spacy.load("en_core_web_md")
    zs_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    thresholds = load_thresholds()

    totals = defaultdict(Counter)
    per_label = defaultdict(Counter)
    records = []

    for row in rows:
        rec = ocr[row["id"]]
        prep = preps[row["id"]]
        gold_tags, _ = gold_tags_on_ocr(prep, rec["aligned_core"])
        gold = core_spans(prep["tokens"], core_only(gold_tags))

        chunks = cached.get(str(row["id"]), [])
        predictions = {
            "rules": list(predict_core_tags(prep["tokens"])),
            "spacy": list(predict_tags_for_row(nlp, prep["tokens"])),
            "crf": crf.predict([doc_to_features(prep)])[0],
            "zero_shot": zero_shot_tags(zs_model, prep, rec["ocr_text"], row["doc_type"], thresholds),
            "comprehend": comprehend_tags(chunks, prep),
        }

        for model in MODELS:
            pred = core_spans(prep["tokens"], core_only(list(predictions[model])))
            n_exact, found = categorize(gold, pred)
            totals[model]["correct"] += n_exact
            for kind, g, p in found:
                totals[model][kind] += 1
                label = g[0] if g else p[0]
                per_label[(model, label)][kind] += 1
                records.append({
                    "model": model,
                    "doc_id": row["id"],
                    "doc_type": row["doc_type"],
                    "category": kind,
                    "gold_label": g[0] if g else "",
                    "gold_text": text_of(prep["tokens"], g) if g else "",
                    "pred_label": p[0] if p else "",
                    "pred_text": text_of(prep["tokens"], p) if p else "",
                })

    os.makedirs("reports", exist_ok=True)
    with open("reports/error_taxonomy_ocr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    print(f"{'Model':<12}{'correct':>9}" + "".join(f"{k:>16}" for k in CATEGORIES) + f"{'total errors':>14}")
    for model in MODELS:
        c = totals[model]
        total = sum(c[k] for k in CATEGORIES)
        print(f"{model:<12}{c['correct']:>9}" + "".join(f"{c[k]:>16}" for k in CATEGORIES) + f"{total:>14}")

    print("\nErrors by label (boundary / type_confusion / missed / spurious):")
    for model in MODELS:
        print(f"\n  {model}")
        for label in sorted(CORE_LABELS):
            c = per_label[(model, label)]
            print(f"    {label:<10}" + "  ".join(f"{k}={c[k]}" for k in CATEGORIES))

    print("\nSaved -> reports/error_taxonomy_ocr.csv")


if __name__ == "__main__":
    main()