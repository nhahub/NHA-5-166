import json
import joblib
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from gold import CORE_LABELS
from preprocessing import preprocess
from train_crf import doc_to_features


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_only(tags):
    return [t if t == "O" or t[2:] in CORE_LABELS else "O" for t in tags]


def gold_tags_on_ocr(prep, aligned):
    tags = ["O"] * len(prep["tokens"])
    text = prep["text"]
    cursor = 0
    missing = 0
    for ent in aligned:
        if ent["label"] not in CORE_LABELS:
            continue
        target = ent.get("matched_text")
        if not target:
            missing += 1
            continue
        s = text.find(target, cursor)
        if s < 0:
            s = text.find(target)
        if s < 0:
            missing += 1
            continue
        e = s + len(target)
        cursor = e
        inside = [i for i, (a, b) in enumerate(prep["offsets"]) if a >= s and b <= e]
        if not inside:
            missing += 1
            continue
        tags[inside[0]] = "B-" + ent["label"]
        for i in inside[1:]:
            tags[i] = "I-" + ent["label"]
    return tags, missing


def main():
    gold_rows = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}
    crf = joblib.load("models/crf_model.joblib")

    y_true, y_pred, types = [], [], []
    total_missing = 0
    for row in gold_rows:
        rec = ocr[row["id"]]
        prep = preprocess(rec["ocr_text"])
        feats = doc_to_features({"tokens": prep["tokens"], "pos": prep["pos"]})
        pred = crf.predict([feats])[0]
        gold, missing = gold_tags_on_ocr(prep, rec["aligned_core"])
        total_missing += missing
        y_true.append(core_only(gold))
        y_pred.append(core_only(list(pred)))
        types.append(row["doc_type"])

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"{'Label':<10}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for label in sorted(CORE_LABELS):
        r = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        print(f"{label:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}{int(r['support']):>10}")
    for name in ["micro avg", "macro avg"]:
        r = report[name]
        print(f"{name:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}")

    by_type = {}
    for t, yt, yp in zip(types, y_true, y_pred):
        by_type.setdefault(t, ([], []))
        by_type[t][0].append(yt)
        by_type[t][1].append(yp)
    per_type = {}
    print("\nMicro F1 by document type (OCR):")
    for dt, (yt, yp) in sorted(by_type.items()):
        rep = classification_report(yt, yp, mode="strict", scheme=IOB2, output_dict=True)
        per_type[dt] = round(rep["micro avg"]["f1-score"], 4)
        print(f"{dt:<15}{per_type[dt]:.4f}")

    with open("reports/evaluate_test_clean.json", encoding="utf-8") as f:
        clean = json.load(f)
    print(f"\nClean micro F1: {clean['per_label']['micro avg']['f1-score']:.4f}")
    print(f"OCR micro F1:   {report['micro avg']['f1-score']:.4f}")
    print(f"Gold entities not found in OCR text: {total_missing}")

    with open("reports/evaluate_test_ocr.json", "w", encoding="utf-8") as f:
        json.dump(
            {"per_label": report, "micro_f1_by_type": per_type, "entities_not_found": total_missing},
            f,
            indent=2,
            default=lambda o: o.item(),
        )
    print("Saved -> reports/evaluate_test_ocr.json")


if __name__ == "__main__":
    main()