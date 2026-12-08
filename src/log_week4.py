import csv
import json
from collections import Counter

import mlflow

EXPERIMENT = "doc-entity-extraction-week4"
LABELS = ["DATE", "LOC", "ORG", "PER", "PRODUCT", "REF"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def log_seqeval(report, prefix):
    metrics = {}
    for label in LABELS:
        r = report.get(label, {})
        metrics[f"{prefix}_{label}_precision"] = r.get("precision", 0.0)
        metrics[f"{prefix}_{label}_recall"] = r.get("recall", 0.0)
        metrics[f"{prefix}_{label}_f1"] = r.get("f1-score", 0.0)
    for name, key in [("micro", "micro avg"), ("macro", "macro avg")]:
        r = report[key]
        metrics[f"{prefix}_{name}_precision"] = r["precision"]
        metrics[f"{prefix}_{name}_recall"] = r["recall"]
        metrics[f"{prefix}_{name}_f1"] = r["f1-score"]
    mlflow.log_metrics(metrics)


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT)

    clean = load("reports/evaluate_test_clean.json")["per_label"]
    ocr_full = load("reports/evaluate_test_ocr.json")
    zs_test = load("reports/zero_shot_test_clean.json")
    zs_tuned = load("reports/zero_shot_tuned_val_invoice.json")
    thresholds = load("reports/zero_shot_thresholds.json")

    with mlflow.start_run(run_name="crf_clean_test"):
        mlflow.log_params({"model": "CRF", "input": "clean text", "split": "test (80 docs)", "scorer": "seqeval strict IOB2"})
        log_seqeval(clean, "clean")
        mlflow.log_artifact("reports/evaluate_test_clean.json")

    with mlflow.start_run(run_name="crf_ocr_test"):
        mlflow.log_params({"model": "CRF", "input": "Textract OCR text", "split": "test (80 docs)", "scorer": "seqeval strict IOB2"})
        log_seqeval(ocr_full["per_label"], "ocr")
        mlflow.log_metric("entities_not_found", ocr_full["entities_not_found"])
        mlflow.log_artifact("reports/evaluate_test_ocr.json")

    with mlflow.start_run(run_name="zero_shot_test_clean"):
        mlflow.log_params({"model": "GLiNER gliner_small-v2.1", "input": "clean text", "split": "test (80 docs)", "tuned_on": "validation invoices only"})
        for core, cfg in thresholds.items():
            mlflow.log_param(f"zs_{core}_wording", cfg["candidate"])
            mlflow.log_param(f"zs_{core}_threshold", cfg["threshold"])
        log_seqeval(zs_test["zero_shot"], "zs")
        for dt, f1 in zs_test["micro_f1_by_type"].items():
            mlflow.log_metric(f"zs_micro_f1_{dt}", f1)
        mlflow.log_artifact("reports/zero_shot_test_clean.json")
        mlflow.log_artifact("reports/zero_shot_thresholds.json")

    with mlflow.start_run(run_name="zero_shot_vs_crf_validation_invoices"):
        mlflow.log_params({"split": "validation (100 invoices)", "purpose": "tuning only"})
        log_seqeval(zs_tuned["zero_shot"], "val_zs")
        log_seqeval(zs_tuned["crf"], "val_crf")
        mlflow.log_artifact("reports/zero_shot_tuned_val_invoice.json")

    with open("reports/error_analysis_clean.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(r["category"] for r in rows)
    with mlflow.start_run(run_name="error_analysis_crf_clean"):
        mlflow.log_params({"model": "CRF", "input": "clean text", "split": "test (80 docs)"})
        for cat in ["boundary", "type_confusion", "missed", "spurious"]:
            mlflow.log_metric(f"errors_{cat}", counts.get(cat, 0))
        mlflow.log_metric("errors_total", sum(counts.values()))
        mlflow.log_artifact("reports/error_analysis_clean.csv")
    with mlflow.start_run(run_name="ocr_comparison"):
        mlflow.log_params({"split": "test (80 docs)", "input": "Textract OCR text", "scorer": "seqeval strict IOB2"})
        for name, path in [
            ("rules", "reports/rules_ocr_test.json"),
            ("spacy", "reports/spacy_ocr_test.json"),
            ("comprehend", "reports/comprehend_ocr_test.json"),
            ("crf", "reports/evaluate_test_ocr.json"),
            ("zero_shot", "reports/zero_shot_extractor_ocr.json"),
        ]:
            data = load(path)
            report = data.get("per_label", data)
            mlflow.log_metric(f"{name}_ocr_micro_f1", report["micro avg"]["f1-score"])
        mlflow.log_artifact("reports/rules_ocr_test.json")
        mlflow.log_artifact("reports/spacy_ocr_test.json")
        mlflow.log_artifact("reports/comprehend_ocr_test.json")
        mlflow.log_artifact("reports/zero_shot_extractor_ocr.json")

    print(f"Logged 5 runs to experiment '{EXPERIMENT}' in ./mlruns")
    print("To view them in a browser, run: mlflow ui --backend-store-uri ./mlruns")
    print("Then open http://127.0.0.1:5000")


if __name__ == "__main__":
    main()