import json
import os
from collections import Counter

import gold
from baseline import extract_spans_from_tags, read_jsonl
from train_crf import doc_to_features

try:
    import joblib
except ImportError:
    joblib = None


def main():
    if joblib is None or not os.path.exists("models/crf_model.joblib"):
        raise RuntimeError("CRF model not found. Run src/train_crf.py first.")

    test_rows = read_jsonl("data/processed/final_test.jsonl")
    crf = joblib.load("models/crf_model.joblib")
    X_test = [doc_to_features(r) for r in test_rows]
    preds = crf.predict(X_test)

    tp = Counter()
    fp = Counter()
    fn = Counter()
    by_doc_type_f1 = {}

    doc_types = sorted({r["doc_type"] for r in test_rows})
    for dt in doc_types:
        dt_tp = dt_fp = dt_fn = 0
        for r, p_tags in zip(test_rows, preds):
            if r["doc_type"] != dt:
                continue
            g_spans = {
                s for s in extract_spans_from_tags(r["tokens"], r["tags"]) if s[0] in gold.CORE_LABELS
            }
            p_spans = {
                s for s in extract_spans_from_tags(r["tokens"], p_tags) if s[0] in gold.CORE_LABELS
            }
            dt_tp += len(p_spans & g_spans)
            dt_fp += len(p_spans - g_spans)
            dt_fn += len(g_spans - p_spans)
        prec = dt_tp / (dt_tp + dt_fp) if (dt_tp + dt_fp) else 0.0
        rec = dt_tp / (dt_tp + dt_fn) if (dt_tp + dt_fn) else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
        by_doc_type_f1[dt] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    for r, p_tags in zip(test_rows, preds):
        g_spans = {
            s for s in extract_spans_from_tags(r["tokens"], r["tags"]) if s[0] in gold.CORE_LABELS
        }
        p_spans = {
            s for s in extract_spans_from_tags(r["tokens"], p_tags) if s[0] in gold.CORE_LABELS
        }
        for s in p_spans & g_spans:
            tp[s[0]] += 1
        for s in p_spans - g_spans:
            fp[s[0]] += 1
        for s in g_spans - p_spans:
            fn[s[0]] += 1

    per_label = {}
    for lbl in sorted(gold.CORE_LABELS):
        l_tp, l_fp, l_fn = tp[lbl], fp[lbl], fn[lbl]
        p = l_tp / (l_tp + l_fp) if (l_tp + l_fp) else 0.0
        rec = l_tp / (l_tp + l_fn) if (l_tp + l_fn) else 0.0
        f1 = (2 * p * rec) / (p + rec) if (p + rec) else 0.0
        per_label[lbl] = {
            "precision": round(p, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": l_tp,
            "fp": l_fp,
            "fn": l_fn,
        }

    report = {"per_label": per_label, "per_doc_type": by_doc_type_f1}
    os.makedirs("reports", exist_ok=True)
    out_path = "reports/crf_test_errors.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Per-label CRF on gold test:")
    for lbl, m in per_label.items():
        print(f"  {lbl:8s} -> P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} (TP={m['tp']}, FP={m['fp']}, FN={m['fn']})")
    print("Per-doc-type CRF on gold test:", by_doc_type_f1)


if __name__ == "__main__":
    main()