import json
import os

from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from gliner import GLiNER

from gold import CORE_LABELS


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


def main():
    with open("reports/zero_shot_thresholds.json", encoding="utf-8") as f:
        best = json.load(f)
    labels = [best[c]["candidate"] for c in sorted(CORE_LABELS)]
    cand_to_core = {best[c]["candidate"]: c for c in CORE_LABELS}

    rows = read_jsonl("data/processed/final_test.jsonl")
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    raw = [model.predict_entities(r["text"], labels, threshold=0.2) for r in rows]

    y_true, y_pred, types = [], [], []
    for r, ents in zip(rows, raw):
        spans = []
        for e in ents:
            core = cand_to_core[e["label"]]
            if e["score"] >= best[core]["threshold"]:
                spans.append({"start": e["start"], "end": e["end"], "label": core})
        y_pred.append(core_only(spans_to_tags(r["offsets"], spans)))
        y_true.append(core_only(r["tags"]))
        types.append(r["doc_type"])

    zs = classification_report(y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4)
    with open("reports/evaluate_test_clean.json", encoding="utf-8") as f:
        crf = json.load(f)["per_label"]

    print(f"Test documents: {len(rows)}")
    print(f"{'Label':<10}{'Zero-shot F1':>14}{'CRF F1':>10}")
    for label in sorted(CORE_LABELS):
        z = zs.get(label, {}).get("f1-score", 0.0)
        c = crf.get(label, {}).get("f1-score", 0.0)
        print(f"{label:<10}{z:>14.4f}{c:>10.4f}")
    print(f"{'micro avg':<10}{zs['micro avg']['f1-score']:>14.4f}{crf['micro avg']['f1-score']:>10.4f}")
    print(f"{'macro avg':<10}{zs['macro avg']['f1-score']:>14.4f}{crf['macro avg']['f1-score']:>10.4f}")

    by_type = {}
    for t, yt, yp in zip(types, y_true, y_pred):
        by_type.setdefault(t, ([], []))
        by_type[t][0].append(yt)
        by_type[t][1].append(yp)
    per_type = {}
    print("\nZero-shot micro F1 by document type (only invoices were tuned):")
    for dt, (yt, yp) in sorted(by_type.items()):
        rep = classification_report(yt, yp, mode="strict", scheme=IOB2, output_dict=True)
        per_type[dt] = round(rep["micro avg"]["f1-score"], 4)
        print(f"  {dt:<15}{per_type[dt]:.4f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/zero_shot_test_clean.json", "w", encoding="utf-8") as f:
        json.dump({"zero_shot": zs, "micro_f1_by_type": per_type}, f, indent=2, default=lambda o: o.item())
    print("\nSaved -> reports/zero_shot_test_clean.json")


if __name__ == "__main__":
    main()