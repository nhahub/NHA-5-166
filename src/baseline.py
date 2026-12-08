import json
import os

from mlflow_helper import compute_ner_metrics, log_experiment_run
from regex_rules import predict_core_tags


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    val_rows = read_jsonl("data/processed/final_val.jsonl")
    test_rows = read_jsonl("data/processed/final_test.jsonl")

    val_preds = [predict_core_tags(r["tokens"]) for r in val_rows]
    test_preds = [predict_core_tags(r["tokens"]) for r in test_rows]

    val_eval = compute_ner_metrics(val_rows, val_preds)
    test_eval = compute_ner_metrics(test_rows, test_preds)

    os.makedirs("reports", exist_ok=True)
    val_path = "reports/baseline_rules_val.json"
    test_path = "reports/baseline_rules_test.json"
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_eval, f, indent=2)
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_eval, f, indent=2)

    log_experiment_run(
        experiment_name="baseline_rules",
        run_name="rules_val_and_test",
        params={"model": "regex_rules", "entities": "REF,DATE"},
        metrics={
            "val_precision": val_eval["overall"]["precision"],
            "val_recall": val_eval["overall"]["recall"],
            "val_f1": val_eval["overall"]["f1"],
            "test_precision": test_eval["overall"]["precision"],
            "test_recall": test_eval["overall"]["recall"],
            "test_f1": test_eval["overall"]["f1"],
        },
        per_entity=test_eval["per_entity"],
        artifacts=[val_path, test_path],
        extra_dicts={"test_per_entity.json": test_eval["per_entity"]},
    )

    print("Rule baseline (val overall):", val_eval["overall"])
    print("Rule baseline (test overall):", test_eval["overall"])


if __name__ == "__main__":
    main()

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rule_predict_tags(tokens):
    return predict_core_tags(tokens)


def extract_spans_from_tags(tokens, tags):
    spans = set()
    start = None
    label = None
    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            if label is not None:
                spans.add((label, start, i - 1))
            label = tag[2:]
            start = i
        elif tag.startswith("I-"):
            ent = tag[2:]
            if label != ent:
                if label is not None:
                    spans.add((label, start, i - 1))
                label = ent
                start = i
        else:
            if label is not None:
                spans.add((label, start, i - 1))
                label = None
                start = None
    if label is not None:
        spans.add((label, start, len(tokens) - 1))
    return spans


def evaluate_rows(rows, pred_tags_list=None, use_rules=False):
    if pred_tags_list is None:
        if use_rules:
            pred_tags_list = [rule_predict_tags(r["tokens"]) for r in rows]
        else:
            pred_tags_list = [["O"] * len(r["tokens"]) for r in rows]
    metrics = compute_ner_metrics(rows, pred_tags_list)
    overall = metrics.get("overall", {})
    out = dict(metrics)
    out.setdefault("precision", overall.get("precision", 0.0))
    out.setdefault("recall", overall.get("recall", 0.0))
    out.setdefault("f1", overall.get("f1", 0.0))
    return out