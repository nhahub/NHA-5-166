import json
import os
from itertools import product

import joblib
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2
from gliner import GLiNER

from gold import CORE_LABELS
from train_crf import doc_to_features

CANDIDATES = {
    "ORG": ["organization"],
    "PER": ["person name"],
    "LOC": ["location"],
    "DATE": ["date"],
    "PRODUCT": ["product name"],
    "REF": ["reference number", "invoice number", "invoice reference"],
}
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]
ALL_LABELS = [c for cs in CANDIDATES.values() for c in cs]
CAND_TO_CORE = {c: core for core, cs in CANDIDATES.items() for c in cs}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def core_only(tags):
    return [t if t == "O" or t[2:] in CORE_LABELS else "O" for t in tags]


def keep(tags, label):
    return [t if t != "O" and t[2:] == label else "O" for t in tags]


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


def spans_for(ents, cand, threshold):
    return [
        {"start": e["start"], "end": e["end"], "label": CAND_TO_CORE[cand]}
        for e in ents
        if e["label"] == cand and e["score"] >= threshold
    ]


def label_f1(y_true, y_pred, label):
    rep = classification_report(y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True)
    return rep.get(label, {}).get("f1-score", 0.0)


def main():
    rows = [r for r in read_jsonl("data/processed/final_val.jsonl") if r["doc_type"] == "invoice"]
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
    crf = joblib.load("models/crf_model.joblib")

    raw = [model.predict_entities(r["text"], ALL_LABELS, threshold=0.1) for r in rows]

    best = {}
    for core, cands in CANDIDATES.items():
        y_true = [keep(r["tags"], core) for r in rows]
        top = (-1.0, None, None)
        for cand, t in product(cands, THRESHOLDS):
            y_pred = [
                keep(spans_to_tags(r["offsets"], spans_for(ents, cand, t)), core)
                for r, ents in zip(rows, raw)
            ]
            f1 = label_f1(y_true, y_pred, core)
            if f1 > top[0]:
                top = (f1, cand, t)
        best[core] = {"candidate": top[1], "threshold": top[2], "val_f1": round(top[0], 4)}

    final_true = [core_only(r["tags"]) for r in rows]
    final_pred = []
    for r, ents in zip(rows, raw):
        spans = []
        for core, cfg in best.items():
            spans += spans_for(ents, cfg["candidate"], cfg["threshold"])
        final_pred.append(core_only(spans_to_tags(r["offsets"], spans)))

    zs = classification_report(final_true, final_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4)

    crf_pred = [core_only(list(p)) for p in crf.predict([doc_to_features(r) for r in rows])]
    crf_rep = classification_report(final_true, crf_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4)

    print(f"Invoices (validation): {len(rows)}")
    print(f"{'Label':<10}{'Tuned ZS F1':>13}{'CRF F1':>10}  {'Chosen wording':<22}{'Threshold':>10}")
    for label in sorted(CORE_LABELS):
        z = zs.get(label, {}).get("f1-score", 0.0)
        c = crf_rep.get(label, {}).get("f1-score", 0.0)
        print(f"{label:<10}{z:>13.4f}{c:>10.4f}  {best[label]['candidate']:<22}{best[label]['threshold']:>10}")
    print(f"{'micro avg':<10}{zs['micro avg']['f1-score']:>13.4f}{crf_rep['micro avg']['f1-score']:>10.4f}")
    print(f"{'macro avg':<10}{zs['macro avg']['f1-score']:>13.4f}{crf_rep['macro avg']['f1-score']:>10.4f}")

    os.makedirs("reports", exist_ok=True)
    with open("reports/zero_shot_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2)
    with open("reports/zero_shot_tuned_val_invoice.json", "w", encoding="utf-8") as f:
        json.dump({"zero_shot": zs, "crf": crf_rep, "settings": best}, f, indent=2, default=lambda o: o.item())
    print("\nSaved -> reports/zero_shot_thresholds.json")
    print("Saved -> reports/zero_shot_tuned_val_invoice.json")


if __name__ == "__main__":
    main()