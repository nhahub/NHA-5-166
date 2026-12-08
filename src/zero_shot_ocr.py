import json
import os
import re
from collections import Counter

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from gliner import GLiNER

from gold import CORE_LABELS
from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr
from zero_shot_extractor import WORDINGS, DEFAULT_THRESHOLD, load_thresholds, spans_to_tags, core_only


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def grounded(entity_text, raw_text):
    target = norm(entity_text)
    return bool(target) and target in norm(raw_text)


def main():
    thresholds = load_thresholds()
    test = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    y_true, y_pred = [], []
    reasons = Counter()
    rejected_examples = []
    proposed_total = kept_total = 0

    for row in test:
        rec = ocr[row["id"]]
        raw_text = rec["ocr_text"]
        prep = preprocess(raw_text)
        wordings = WORDINGS[row["doc_type"]]

        raw = model.predict_entities(prep["text"], list(wordings), threshold=0.1)
        proposed = []
        for r in raw:
            core = wordings[r["label"]]
            if r["score"] >= thresholds.get(core, DEFAULT_THRESHOLD):
                proposed.append({"text": r["text"], "label": core, "start": r["start"], "end": r["end"]})

        kept = []
        for e in proposed:
            proposed_total += 1
            if not norm(e["text"]):
                reasons["empty span"] += 1
            elif not grounded(e["text"], raw_text):
                reasons["not found in OCR text"] += 1
                if len(rejected_examples) < 8:
                    rejected_examples.append((row["id"], e["label"], e["text"]))
            else:
                kept.append(e)
        kept_total += len(kept)

        gold, _ = gold_tags_on_ocr(prep, rec["aligned_core"])
        y_true.append(core_only(gold))
        y_pred.append(core_only(spans_to_tags(prep["offsets"], kept)))

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"OCR test documents: {len(test)}")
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
    if rejected_examples:
        print("\nRejected examples:")
        for doc_id, label, text in rejected_examples:
            print(f"  {doc_id} [{label}] '{text}'")
    else:
        print("\nNo rejected examples.")

    with open("reports/zero_shot_extractor_test.json", encoding="utf-8") as f:
        clean_micro = json.load(f)["per_label"]["micro avg"]["f1-score"]
    print(f"\nClean micro F1: {clean_micro:.4f}")
    print(f"OCR micro F1:   {report['micro avg']['f1-score']:.4f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/zero_shot_extractor_ocr.json", "w", encoding="utf-8") as f:
        json.dump(
            {"per_label": report, "proposed": proposed_total, "kept": kept_total,
             "rejected_reasons": dict(reasons)},
            f, indent=2, default=lambda o: o.item(),
        )
    print("Saved -> reports/zero_shot_extractor_ocr.json")


if __name__ == "__main__":
    main()