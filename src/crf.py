import json
import os
import re

import joblib
import sklearn_crfsuite

from mlflow_helper import compute_ner_metrics, log_experiment_run


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def word_shape(w):
    out = []
    for ch in w:
        if ch.isupper():
            out.append("X")
        elif ch.islower():
            out.append("x")
        elif ch.isdigit():
            out.append("d")
        else:
            out.append(ch)
    s = "".join(out)
    return re.sub(r"(.)\1{2,}", r"\1+", s)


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
        "w.shape()": word_shape(w),
        "w.prefix2": w[:2].lower(),
        "w.prefix3": w[:3].lower(),
        "w.suffix2": w[-2:].lower(),
        "w.suffix3": w[-3:].lower(),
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
            "-1:w.isdigit()": w1.isdigit(),
            "-1:w.shape()": word_shape(w1),
            "-1:w.suffix3": w1[-3:].lower(),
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
            "+1:w.isupper()": w1.isupper(),
            "+1:w.isdigit()": w1.isdigit(),
            "+1:w.shape()": word_shape(w1),
            "+1:w.prefix3": w1[:3].lower(),
            "+1:pos": p1,
        })
    else:
        feats["EOS"] = True
    return feats


def doc_to_features(row):
    tokens = row["tokens"]
    pos_tags = row.get("pos", ["X"] * len(tokens))
    return [word_features(tokens, pos_tags, i) for i in range(len(tokens))]


def main():
    train_rows = read_jsonl("data/processed/final_train.jsonl")
    val_rows = read_jsonl("data/processed/final_val.jsonl")
    test_rows = read_jsonl("data/processed/final_test.jsonl")

    X_train = [doc_to_features(r) for r in train_rows]
    y_train = [r["tags"] for r in train_rows]
    X_val = [doc_to_features(r) for r in val_rows]
    X_test = [doc_to_features(r) for r in test_rows]

    candidates = [
        (0.05, 0.05),
        (0.1, 0.1),
        (0.2, 0.1),
        (0.1, 0.2),
    ]

    best_score = -1.0
    best_cfg = None
    best_model = None
    best_val_eval = None
    search_history = []

    for c1, c2 in candidates:
        crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs",
            c1=c1,
            c2=c2,
            max_iterations=100,
            all_possible_transitions=True,
        )
        crf.fit(X_train, y_train)
        val_preds = crf.predict(X_val)
        val_eval = compute_ner_metrics(val_rows, val_preds)
        val_f1 = val_eval["overall"]["f1"]

        search_history.append({
            "c1": c1,
            "c2": c2,
            "val_precision": val_eval["overall"]["precision"],
            "val_recall": val_eval["overall"]["recall"],
            "val_f1": val_f1,
        })

        log_experiment_run(
            experiment_name="baseline_crf",
            run_name=f"crf_search_c1_{c1}_c2_{c2}",
            params={"model": "crf_search", "c1": c1, "c2": c2, "max_iter": 100},
            metrics={
                "val_precision": val_eval["overall"]["precision"],
                "val_recall": val_eval["overall"]["recall"],
                "val_f1": val_f1,
            },
        )

        if val_f1 > best_score:
            best_score = val_f1
            best_cfg = (c1, c2)
            best_model = crf
            best_val_eval = val_eval

    test_preds = best_model.predict(X_test)
    test_eval = compute_ner_metrics(test_rows, test_preds)

    os.makedirs("models", exist_ok=True)
    model_path = "models/crf_model.joblib"
    joblib.dump(best_model, model_path)

    os.makedirs("reports", exist_ok=True)
    report_path = "reports/baseline_crf_best.json"
    summary = {
        "best_c1": best_cfg[0],
        "best_c2": best_cfg[1],
        "val": best_val_eval,
        "test": test_eval,
        "search_history": search_history,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log_experiment_run(
        experiment_name="baseline_crf",
        run_name="crf_best_val_and_test",
        params={
            "model": "crf_best",
            "c1": best_cfg[0],
            "c2": best_cfg[1],
            "max_iter": 100,
        },
        metrics={
            "val_precision": best_val_eval["overall"]["precision"],
            "val_recall": best_val_eval["overall"]["recall"],
            "val_f1": best_val_eval["overall"]["f1"],
            "test_precision": test_eval["overall"]["precision"],
            "test_recall": test_eval["overall"]["recall"],
            "test_f1": test_eval["overall"]["f1"],
        },
        per_entity=test_eval["per_entity"],
        artifacts=[report_path, model_path],
        extra_dicts={
            "search_history.json": search_history,
            "test_per_entity.json": test_eval["per_entity"],
        },
    )

    print("Best c1/c2:", best_cfg)
    print("CRF best (val overall):", best_val_eval["overall"])
    print("CRF best (test overall):", test_eval["overall"])


if __name__ == "__main__":
    main()