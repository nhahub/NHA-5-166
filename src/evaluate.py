import json
import joblib
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from gold import CORE_LABELS
from train_crf import doc_to_features


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_only(tags):
    return [t if t == "O" or t[2:] in CORE_LABELS else "O" for t in tags]


def main():
    rows = read_jsonl("data/processed/final_test.jsonl")
    crf = joblib.load("models/crf_model.joblib")

    y_true = [core_only(r["tags"]) for r in rows]
    y_pred = [core_only(p) for p in crf.predict([doc_to_features(r) for r in rows])]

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
    for row, t, p in zip(rows, y_true, y_pred):
        by_type.setdefault(row["doc_type"], ([], []))
        by_type[row["doc_type"]][0].append(t)
        by_type[row["doc_type"]][1].append(p)

    per_type = {}
    print("\nMicro F1 by document type:")
    for dt, (t, p) in sorted(by_type.items()):
        rep = classification_report(t, p, mode="strict", scheme=IOB2, output_dict=True)
        per_type[dt] = round(rep["micro avg"]["f1-score"], 4)
        print(f"{dt:<15}{per_type[dt]:.4f}")

    with open("reports/evaluate_test_clean.json", "w", encoding="utf-8") as f:
            json.dump({"per_label": report, "micro_f1_by_type": per_type}, f, indent=2, default=lambda o: o.item())
    print("\nSaved -> reports/evaluate_test_clean.json")


if __name__ == "__main__":
    main()