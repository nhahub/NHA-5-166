import json
import os

import spacy
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from gold import CORE_LABELS
from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr, core_only
from spacy_baseline import predict_tags_for_row


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    nlp = spacy.load("en_core_web_md")
    test = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}

    y_true, y_pred = [], []
    for row in test:
        rec = ocr[row["id"]]
        prep = preprocess(rec["ocr_text"])
        gold, _ = gold_tags_on_ocr(prep, rec["aligned_core"])
        pred = predict_tags_for_row(nlp, prep["tokens"])
        y_true.append(core_only(gold))
        y_pred.append(core_only(list(pred)))

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"spaCy on OCR text ({len(test)} test documents)")
    print(f"{'Label':<10}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for label in sorted(CORE_LABELS):
        r = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        print(f"{label:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}{int(r['support']):>10}")
    for name in ["micro avg", "macro avg"]:
        r = report[name]
        print(f"{name:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}")

    with open("reports/baseline_spacy_test.json", encoding="utf-8") as f:
        clean = json.load(f)["overall"]["f1"]
    print(f"\nClean micro F1: {clean:.4f}")
    print(f"OCR micro F1:   {report['micro avg']['f1-score']:.4f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/spacy_ocr_test.json", "w", encoding="utf-8") as f:
        json.dump({"per_label": report}, f, indent=2, default=lambda o: o.item())
    print("Saved -> reports/spacy_ocr_test.json")


if __name__ == "__main__":
    main()