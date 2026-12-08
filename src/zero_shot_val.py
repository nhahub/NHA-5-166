import json
import os

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from gliner import GLiNER

from gold import CORE_LABELS

LABEL_MAP = {
    "organization": "ORG",
    "person name": "PER",
    "location": "LOC",
    "date": "DATE",
    "product name": "PRODUCT",
    "reference number": "REF",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_only(tags):
    return [t if t == "O" or t[2:] in CORE_LABELS else "O" for t in tags]


def char_spans_to_tags(offsets, spans):
    tags = ["O"] * len(offsets)
    for sp in sorted(spans, key=lambda s: s["start"]):
        inside = [i for i, (a, b) in enumerate(offsets) if a >= sp["start"] and b <= sp["end"]]
        if not inside:
            continue
        tags[inside[0]] = "B-" + sp["label"]
        for i in inside[1:]:
            tags[i] = "I-" + sp["label"]
    return tags


def main():
    rows = [r for r in read_jsonl("data/processed/final_val.jsonl") if r["doc_type"] == "invoice"]
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    y_true, y_pred = [], []
    for r in rows:
        ents = model.predict_entities(r["text"], list(LABEL_MAP), threshold=0.5)
        spans = [
            {"start": e["start"], "end": e["end"], "label": LABEL_MAP[e["label"]]}
            for e in ents
        ]
        y_pred.append(core_only(char_spans_to_tags(r["offsets"], spans)))
        y_true.append(core_only(r["tags"]))

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"Invoices scored: {len(rows)}")
    print(f"{'Label':<10}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for label in sorted(CORE_LABELS):
        r = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        print(f"{label:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}{int(r['support']):>10}")
    for name in ["micro avg", "macro avg"]:
        r = report[name]
        print(f"{name:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/zero_shot_val_invoice.json", "w", encoding="utf-8") as f:
        json.dump({"per_label": report}, f, indent=2, default=lambda o: o.item())
    print("\nSaved -> reports/zero_shot_val_invoice.json")


if __name__ == "__main__":
    main()