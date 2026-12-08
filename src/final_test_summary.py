import json
import os

import joblib

import gold
from comprehend_baseline import project_entities_to_tokens, split_tokens_into_chunks
from crf import doc_to_features
from mlflow_helper import compute_ner_metrics, log_experiment_run
from regex_rules import predict_core_tags
from spacy_baseline import predict_tags_for_row

try:
    import spacy
except ImportError:
    spacy = None


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_comprehend_cached(test_rows):
    cache_dir = "reports/comprehend_cache"
    if not os.path.isdir(cache_dir):
        return None
    candidates = sorted(
        [os.path.join(cache_dir, f) for f in os.listdir(cache_dir) if f.endswith(".json")],
        key=os.path.getmtime,
        reverse=True,
    )
    if not candidates:
        return None
    with open(candidates[0], encoding="utf-8") as f:
        cached = json.load(f)
    preds = []
    for r, item in zip(test_rows, cached):
        row_tags = ["O"] * len(r["tokens"])
        for ch in item["chunks"]:
            sub_tokens = r["tokens"][ch["start"] : ch["end"] + 1]
            sub_tags = project_entities_to_tokens(sub_tokens, ch["start"], ch["text"], ch["entities"])
            for idx, t in enumerate(sub_tags):
                if t != "O":
                    row_tags[ch["start"] + idx] = t
        preds.append(row_tags)
    return preds


def main():
    test_rows = read_jsonl("data/processed/final_test.jsonl")
    labels = sorted(list(gold.CORE_LABELS))

    results = {}
    results["Rules"] = compute_ner_metrics(test_rows, [predict_core_tags(r["tokens"]) for r in test_rows])

    if spacy is not None:
        nlp = spacy.load("en_core_web_md")
        results["spaCy"] = compute_ner_metrics(test_rows, [predict_tags_for_row(nlp, r["tokens"]) for r in test_rows])

    crf_path = "models/crf_model.joblib"
    if os.path.exists(crf_path):
        crf = joblib.load(crf_path)
        X_test = [doc_to_features(r) for r in test_rows]
        results["CRF"] = compute_ner_metrics(test_rows, crf.predict(X_test))

    comp_preds = load_comprehend_cached(test_rows)
    if comp_preds is not None:
        results["Comprehend"] = compute_ner_metrics(test_rows, comp_preds)

    os.makedirs("reports", exist_ok=True)
    md_lines = [
        "# Week 3 — Test Set Results (Clean Text)",
        "",
        "| Model | Overall F1 | " + " | ".join([f"{lbl} F1" for lbl in labels]) + " |",
        "|---|---:|" + "|".join(["---:" for _ in labels]) + "|",
    ]
    for name, ev in results.items():
        ov_f1 = ev["overall"]["f1"]
        lbl_f1s = [str(ev["per_entity"][lbl]["f1"]) for lbl in labels]
        md_lines.append(f"| {name} | {ov_f1} | " + " | ".join(lbl_f1s) + " |")

    md_text = "\n".join(md_lines)
    with open("reports/week3_test_table.md", "w", encoding="utf-8") as f:
        f.write(md_text + "\n")
    with open("reports/week3_test_table.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + md_text + "\n")
    log_experiment_run(
        experiment_name="baseline_crf",
        run_name="week3_final_test_comparison",
        params={"models_compared": ", ".join(results.keys()), "labels": ", ".join(labels)},
        metrics={f"{k.lower()}_test_f1": v["overall"]["f1"] for k, v in results.items()},
        artifacts=["reports/week3_test_table.md", "reports/week3_test_table.json"],
    )


if __name__ == "__main__":
    main()