import json
import os
from collections import Counter

import gold

try:
    import joblib
except ImportError:
    joblib = None

try:
    import sklearn_crfsuite
except ImportError:
    sklearn_crfsuite = None

try:
    import mlflow
except ImportError:
    mlflow = None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_features(tokens, pos_tags, i):
    w = tokens[i]
    pos = pos_tags[i] if i < len(pos_tags) else "X"
    feats = {
        "bias": 1.0,
        "w.lower()": w.lower(),
        "w.istitle()": w.istitle(),
        "w.isupper()": w.isupper(),
        "w.isdigit()": w.isdigit(),
        "w.isalnum()": w.isalnum(),
        "w.len": min(len(w), 15),
        "pos": pos,
        "pos[:2]": pos[:2],
    }
    if i > 0:
        w1 = tokens[i - 1]
        p1 = pos_tags[i - 1] if i - 1 < len(pos_tags) else "X"
        feats.update({
            "-1:w.lower()": w1.lower(),
            "-1:w.istitle()": w1.istitle(),
            "-1:w.isupper()": w1.isupper(),
            "-1:pos": p1,
        })
    else:
        feats["BOS"] = True

    if i < len(tokens) - 1:
        w1 = tokens[i + 1]
        p1 = pos_tags[i + 1] if i + 1 < len(pos_tags) else "X"
        feats.update({
            "+1:w.lower()": w1.lower(),
            "+1:w.istitle()": w1.istitle(),
            "+1:pos": p1,
        })
    else:
        feats["EOS"] = True
    return feats


def doc_to_features(row):
    tokens = row["tokens"]
    pos_tags = row.get("pos", ["X"] * len(tokens))
    return [word_features(tokens, pos_tags, i) for i in range(len(tokens))]


def extract_spans_from_tags(tokens, tags):
    spans = set()
    cur_label = None
    start = None
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_label is not None:
                spans.add((cur_label, start, i - 1))
            cur_label = tag[2:]
            start = i
        elif tag.startswith("I-") and cur_label == tag[2:]:
            continue
        else:
            if cur_label is not None:
                spans.add((cur_label, start, i - 1))
                cur_label = None
                start = None
    if cur_label is not None:
        spans.add((cur_label, start, len(tags) - 1))
    return spans


def evaluate_predictions(rows, pred_tag_seqs):
    tp = Counter()
    fp = Counter()
    fn = Counter()
    for r, preds in zip(rows, pred_tag_seqs):
        gold_spans = {
            s for s in extract_spans_from_tags(r["tokens"], r["tags"]) if s[0] in gold.CORE_LABELS
        }
        pred_spans = {
            s for s in extract_spans_from_tags(r["tokens"], preds) if s[0] in gold.CORE_LABELS
        }
        for s in pred_spans & gold_spans:
            tp[s[0]] += 1
        for s in pred_spans - gold_spans:
            fp[s[0]] += 1
        for s in gold_spans - pred_spans:
            fn[s[0]] += 1

    tot_tp = sum(tp.values())
    tot_fp = sum(fp.values())
    tot_fn = sum(fn.values())
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tot_tp,
        "fp": tot_fp,
        "fn": tot_fn,
    }


def main():
    if sklearn_crfsuite is None:
        raise RuntimeError("Missing sklearn-crfsuite. Install with: pip install sklearn-crfsuite")

    train_rows = read_jsonl("data/processed/final_train.jsonl")
    val_rows = read_jsonl("data/processed/final_val.jsonl")

    X_train = [doc_to_features(r) for r in train_rows]
    y_train = [r["tags"] for r in train_rows]
    X_val = [doc_to_features(r) for r in val_rows]

    c1, c2, max_iter = 0.1, 0.1, 100
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=c1,
        c2=c2,
        max_iterations=max_iter,
        all_possible_transitions=True,
    )
    crf.fit(X_train, y_train)
    val_preds = crf.predict(X_val)
    metrics = evaluate_predictions(val_rows, val_preds)

    os.makedirs("reports", exist_ok=True)
    out_path = "reports/baseline_crf_val.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    os.makedirs("models", exist_ok=True)
    model_path = "models/crf_model.joblib"
    if joblib is not None:
        joblib.dump(crf, model_path)

    rules_path = "reports/baseline_rules_val.json"
    comparison = {"crf_baseline": metrics}
    if os.path.exists(rules_path):
        with open(rules_path, encoding="utf-8") as f:
            comparison["rules_baseline"] = json.load(f)
    with open("reports/baselines_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    if mlflow is not None:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("doc-entity-extraction-week3")
        with mlflow.start_run(run_name="crf_baseline"):
            mlflow.log_params({"model": "crf", "c1": c1, "c2": c2, "max_iter": max_iter})
            mlflow.log_metrics({
                "val_precision": metrics["precision"],
                "val_recall": metrics["recall"],
                "val_f1": metrics["f1"],
            })
            if os.path.exists("reports/baselines_comparison.json"):
                mlflow.log_artifact("reports/baselines_comparison.json")

    print("CRF baseline (val):", metrics)
    print("Saved model ->", model_path)


if __name__ == "__main__":
    main()