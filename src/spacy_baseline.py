import json
import os

import gold
from mlflow_helper import compute_ner_metrics, log_experiment_run
from regex_rules import REF_PATTERN

try:
    import spacy
    from spacy.tokens import Doc
except ImportError:
    spacy = None
    Doc = None

SPACY_LABEL_MAP = {
    "PERSON": "PER",
    "ORG": "ORG",
    "GPE": "LOC",
    "LOC": "LOC",
    "FAC": "LOC",
    "DATE": "DATE",
    "PRODUCT": "PRODUCT",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def predict_tags_for_row(nlp, tokens):
    if not tokens:
        return []
    doc = Doc(nlp.vocab, words=tokens)
    for _, proc in nlp.pipeline:
        if _ != "ner":
            doc = proc(doc)
    ner = nlp.get_pipe("ner")
    doc = ner(doc)

    tags = ["O"] * len(tokens)
    for ent in doc.ents:
        mapped = SPACY_LABEL_MAP.get(ent.label_)
        if mapped not in gold.CORE_LABELS:
            continue
        for idx in range(ent.start, ent.end):
            if idx < len(tags) and tags[idx] == "O":
                tags[idx] = f"B-{mapped}" if idx == ent.start else f"I-{mapped}"

    for i, tok in enumerate(tokens):
        if REF_PATTERN.fullmatch(tok.strip()):
            tags[i] = "B-REF"

    return tags


def main():
    if spacy is None:
        raise RuntimeError("Missing spacy. Install with: pip install spacy")

    model_name = "en_core_web_md"
    nlp = spacy.load(model_name)

    val_rows = read_jsonl("data/processed/final_val.jsonl")
    test_rows = read_jsonl("data/processed/final_test.jsonl")

    val_preds = [predict_tags_for_row(nlp, r["tokens"]) for r in val_rows]
    test_preds = [predict_tags_for_row(nlp, r["tokens"]) for r in test_rows]

    val_eval = compute_ner_metrics(val_rows, val_preds)
    test_eval = compute_ner_metrics(test_rows, test_preds)

    os.makedirs("reports", exist_ok=True)
    val_path = "reports/baseline_spacy_val.json"
    test_path = "reports/baseline_spacy_test.json"
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_eval, f, indent=2)
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_eval, f, indent=2)

    log_experiment_run(
        experiment_name="baseline_spacy",
        run_name="spacy_en_core_web_md_plus_ref_regex",
        params={"model": model_name, "ref_fallback": "regex"},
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

    print("spaCy baseline (val overall):", val_eval["overall"])
    print("spaCy baseline (test overall):", test_eval["overall"])


if __name__ == "__main__":
    main()