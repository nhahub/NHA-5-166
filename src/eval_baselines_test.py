import json
import os

from baseline import evaluate_rows, read_jsonl, rule_predict_tags
from train_crf import doc_to_features, evaluate_predictions

try:
    import joblib
except ImportError:
    joblib = None

try:
    import mlflow
except ImportError:
    mlflow = None


def main():
    test_rows = read_jsonl("data/processed/final_test.jsonl")

    rules_metrics = evaluate_rows(test_rows, use_rules=True)
    result = {"rules_test": rules_metrics}

    model_path = "models/crf_model.joblib"
    if joblib is not None and os.path.exists(model_path):
        crf = joblib.load(model_path)
        X_test = [doc_to_features(r) for r in test_rows]
        crf_preds = crf.predict(X_test)
        crf_metrics = evaluate_predictions(test_rows, crf_preds)
        result["crf_test"] = crf_metrics

    os.makedirs("reports", exist_ok=True)
    out_path = "reports/baselines_test.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if mlflow is not None:
        mlflow.set_tracking_uri("file:./mlruns")
        mlflow.set_experiment("doc-entity-extraction-week3")
        with mlflow.start_run(run_name="baselines_gold_test"):
            mlflow.log_metrics({
                "test_rules_precision": rules_metrics["precision"],
                "test_rules_recall": rules_metrics["recall"],
                "test_rules_f1": rules_metrics["f1"],
            })
            if "crf_test" in result:
                mlflow.log_metrics({
                    "test_crf_precision": result["crf_test"]["precision"],
                    "test_crf_recall": result["crf_test"]["recall"],
                    "test_crf_f1": result["crf_test"]["f1"],
                })
            mlflow.log_artifact(out_path)

    print("Gold test evaluation:", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()