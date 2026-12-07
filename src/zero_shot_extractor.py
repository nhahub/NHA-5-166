import json
import os
from collections import Counter

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from gliner import GLiNER

from gold import CORE_LABELS

DEFAULT_THRESHOLD = 0.4

WORDINGS = {
    "invoice": {
        "organization": "ORG",
        "person name": "PER",
        "location": "LOC",
        "date": "DATE",
        "product name": "PRODUCT",
        "invoice number": "REF",
    },
    "purchase_order": {
        "organization": "ORG",
        "person name": "PER",
        "location": "LOC",
        "date": "DATE",
        "product name": "PRODUCT",
        "order number": "REF",
    },
    "email": {
        "organization": "ORG",
        "person name": "PER",
        "location": "LOC",
        "date": "DATE",
        "reference number": "REF",
    },
    "cv": {
        "organization": "ORG",
        "person name": "PER",
        "location": "LOC",
        "date": "DATE",
    },
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_only(tags):
    return [t if t == "O" or t[2:] in CORE_LABELS else "O" for t in tags]


def spans_to_tags(offsets, spans):
    tags = ["O"] * len(offsets)
    for sp in sorted(spans, key=lambda s: s["start"]):
        inside = [i for i, (a, b) in enumerate(offsets) if a >= sp["start"] and b <= sp["end"]]
        if not inside:
            continue
        tags[inside[0]] = "B-" + sp["label"]
        for i in inside[1:]:
            tags[i] = "I-" + sp["label"]
    return tags


def load_thresholds():
    with open("reports/zero_shot_thresholds.json", encoding="utf-8") as f:
        best = json.load(f)
    return {core: cfg["threshold"] for core, cfg in best.items()}


def validate(source_text, entities):
    kept, rejected = [], []
    for e in entities:
        span = source_text[e["start"]:e["end"]]
        if not span.strip():
            rejected.append((e, "empty span"))
        elif span != e["text"]:
            rejected.append((e, "span mismatch"))
        elif span not in source_text:
            rejected.append((e, "not found in source text"))
        else:
            kept.append(e)
    return kept, rejected


def extract(model, text, doc_type, thresholds):
    wordings = WORDINGS[doc_type]
    raw = model.predict_entities(text, list(wordings), threshold=0.1)
    proposed = []
    for r in raw:
        core = wordings[r["label"]]
        if r["score"] >= thresholds.get(core, DEFAULT_THRESHOLD):
            proposed.append({
                "text": r["text"],
                "label": core,
                "start": r["start"],
                "end": r["end"],
                "score": round(float(r["score"]), 4),
                "source": "zero_shot",
            })
    return validate(text, proposed)


def main():
    thresholds = load_thresholds()
    rows = read_jsonl("data/processed/final_test.jsonl")
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    y_true, y_pred = [], []
    reasons = Counter()
    proposed_total = kept_total = 0
    documents = []
    for r in rows:
        kept, rejected = extract(model, r["text"], r["doc_type"], thresholds)
        proposed_total += len(kept) + len(rejected)
        kept_total += len(kept)
        for _, why in rejected:
            reasons[why] += 1
        y_pred.append(core_only(spans_to_tags(r["offsets"], kept)))
        y_true.append(core_only(r["tags"]))
        documents.append({
            "id": r["id"],
            "doc_type": r["doc_type"],
            "entities": [
                {"text": e["text"], "label": e["label"], "source": e["source"]}
                for e in kept
            ],
        })

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"Test documents: {len(rows)}")
    print(f"{'Label':<10}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for label in sorted(CORE_LABELS):
        r = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        print(f"{label:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}{int(r['support']):>10}")
    for name in ["micro avg", "macro avg"]:
        r = report[name]
        print(f"{name:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}")

    print(f"\nEntities proposed: {proposed_total}")
    print(f"Kept after validation: {kept_total}")
    print(f"Rejected by validator: {proposed_total - kept_total}")
    for why, n in reasons.items():
        print(f"  {why}: {n}")

    seen = set()
    examples = []
    for d in documents:
        if d["doc_type"] not in seen:
            seen.add(d["doc_type"])
            examples.append(d)

    os.makedirs("reports", exist_ok=True)
    os.makedirs("examples", exist_ok=True)
    with open("reports/zero_shot_extractor_test.json", "w", encoding="utf-8") as f:
        json.dump({"per_label": report, "proposed": proposed_total, "kept": kept_total, "rejected_reasons": dict(reasons)}, f, indent=2, default=lambda o: o.item())
    with open("examples/zero_shot_example.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)

    print("\nSaved -> reports/zero_shot_extractor_test.json")
    print("Saved -> examples/zero_shot_example.json (one document per type)")


if __name__ == "__main__":
    main()