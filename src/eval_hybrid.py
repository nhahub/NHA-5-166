import json
import os
import re
import sys
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2

sys.path.insert(0, "src")
from evaluate_ocr import read_jsonl, core_only, gold_tags_on_ocr
from preprocessing import preprocess
from eval_model import align_word_predictions
from hybrid_policy import merge_hybrid_entities

try:
    import mlflow
    from mlflow_helper import TRACKING_URI
except Exception:
    mlflow = None
    TRACKING_URI = "sqlite:///mlflow.db"

CORE_LABELS = {"PER", "ORG", "LOC", "DATE", "PRODUCT", "REF"}
ALL_TABLE_LABELS = ["PER", "ORG", "LOC", "DATE", "PRODUCT", "REF"]


def bio_to_spans(tokens: list[str], tags: list[str], offsets: list | None = None, text: str = "") -> list[dict]:
    spans = []
    cur_label = None
    cur_start_tok = None
    cur_end_tok = None

    def flush():
        if cur_label is None:
            return
        if offsets and len(offsets) > cur_end_tok and text:
            s_char = offsets[cur_start_tok][0]
            e_char = offsets[cur_end_tok][1]
            span_text = text[s_char:e_char]
        else:
            s_char = None
            e_char = None
            span_text = " ".join(tokens[cur_start_tok : cur_end_tok + 1])
        spans.append({
            "label": cur_label,
            "text": span_text,
            "start": s_char,
            "end": e_char,
        })

    for i, tag in enumerate(tags):
        if tag == "O" or "-" not in tag:
            flush()
            cur_label = None
            cur_start_tok = None
            cur_end_tok = None
            continue
        prefix, lbl = tag.split("-", 1)
        if lbl not in CORE_LABELS:
            flush()
            cur_label = None
            cur_start_tok = None
            cur_end_tok = None
            continue
        if prefix == "B" or cur_label != lbl:
            flush()
            cur_label = lbl
            cur_start_tok = i
            cur_end_tok = i
        elif prefix == "I" and cur_label == lbl:
            cur_end_tok = i

    flush()
    return spans


def spans_to_bio(tokens: list[str], entities: list[dict], offsets: list | None = None, text: str = "") -> list[str]:
    bio = ["O"] * len(tokens)
    if not tokens or not offsets or not text:
        return bio

    valid_ents = [
        e for e in entities
        if e.get("label") in CORE_LABELS
        and e.get("start") is not None
        and e.get("end") is not None
        and e["end"] > e["start"]
    ]
    valid_ents.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))

    for ent in valid_ents:
        lbl = ent["label"]
        e_start, e_end = ent["start"], ent["end"]
        hit_indices = []
        for idx, off in enumerate(offsets):
            if not off or len(off) < 2:
                continue
            t_start, t_end = off[0], off[1]
            if t_end <= t_start:
                continue
            if not (e_end <= t_start or e_start >= t_end):
                hit_indices.append(idx)
        if not hit_indices:
            continue
        first = True
        for idx in hit_indices:
            if bio[idx] != "O":
                continue
            bio[idx] = f"B-{lbl}" if first else f"I-{lbl}"
            first = False

    return bio


def compute_offsets_from_tokens(text: str, tokens: list[str]) -> list[list[int]]:
    offsets = []
    cursor = 0
    for tok in tokens:
        pos = text.find(tok, cursor)
        if pos == -1:
            pos = text.lower().find(tok.lower(), cursor)
        if pos == -1:
            offsets.append([cursor, cursor])
        else:
            offsets.append([pos, pos + len(tok)])
            cursor = pos + len(tok)
    return offsets


def predict_distilbert_spans(model, tokenizer, id2label, tokens: list[str], offsets: list, text: str) -> list[dict]:
    if not tokens:
        return []
    enc = tokenizer(
        [tokens],
        is_split_into_words=True,
        truncation=True,
        max_length=256,
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits.cpu().numpy()
    pred_ids = np.argmax(logits, axis=-1)[0]
    pred_tags = align_word_predictions(enc.word_ids(0), pred_ids, id2label, len(tokens))
    return bio_to_spans(tokens, core_only(pred_tags), offsets=offsets, text=text)


def evaluate_split(split_name: str, rows_with_prep: list[dict], model, tokenizer, id2label):
    y_true = []
    y_pred = []
    total_conflicts = 0
    conflict_docs = 0

    for item in rows_with_prep:
        text = item["text"]
        tokens = item["tokens"]
        offsets = item["offsets"]
        gold_tags = item["gold_tags"]
        doc_type = item.get("doc_type", "")

        db_spans = predict_distilbert_spans(model, tokenizer, id2label, tokens, offsets, text)
        merged_out = merge_hybrid_entities(
            text=text,
            distilbert_ents=db_spans,
            gliner_ents=None,
            expense_ents=None,
            doc_type=doc_type,
        )
        total_conflicts += merged_out["conflict_count"]
        if merged_out["conflict_count"] > 0:
            conflict_docs += 1

        pred_tags = spans_to_bio(tokens, merged_out["entities"], offsets=offsets, text=text)
        y_true.append(core_only(gold_tags))
        y_pred.append(core_only(pred_tags))

    rep = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    per_label = {
        k: {mk: (int(mv) if mk == "support" else float(mv)) for mk, mv in v.items()}
        for k, v in rep.items()
        if isinstance(v, dict)
    }

    return {
        "policy_name": "hybrid_v1",
        "components": "distilbert_aug_v2 + regex (without gliner)",
        "split": split_name,
        "samples": len(y_true),
        "precision": float(precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "total_conflicts": total_conflicts,
        "conflict_docs": conflict_docs,
        "per_label": per_label,
    }


def fmt_cell(per_label: dict, lbl: str) -> str:
    info = per_label.get(lbl)
    if not info or info.get("support", 0) == 0:
        return "—"
    return f"{info['f1-score']:.4f}"


def update_week5_report(clean_res: dict, ocr_res: dict, report_path: str = "reports/week5_report.md"):
    clean_row = (
        f"| Hybrid (`hybrid_v1`, DistilBERT+Regex) | "
        f"{fmt_cell(clean_res['per_label'], 'PER')} | "
        f"{fmt_cell(clean_res['per_label'], 'ORG')} | "
        f"{fmt_cell(clean_res['per_label'], 'LOC')} | "
        f"{fmt_cell(clean_res['per_label'], 'DATE')} | "
        f"{fmt_cell(clean_res['per_label'], 'PRODUCT')} | "
        f"{fmt_cell(clean_res['per_label'], 'REF')} | "
        f"{clean_res['f1']:.4f} |"
    )
    ocr_row = (
        f"| Hybrid (`hybrid_v1`, DistilBERT+Regex) | "
        f"{fmt_cell(ocr_res['per_label'], 'PER')} | "
        f"{fmt_cell(ocr_res['per_label'], 'ORG')} | "
        f"{fmt_cell(ocr_res['per_label'], 'LOC')} | "
        f"{fmt_cell(ocr_res['per_label'], 'DATE')} | "
        f"{fmt_cell(ocr_res['per_label'], 'PRODUCT')} | "
        f"{fmt_cell(ocr_res['per_label'], 'REF')} | "
        f"{ocr_res['f1']:.4f} |"
    )

    if os.path.exists(report_path):
        with open(report_path, encoding="utf-8") as f:
            content = f.read()
    else:
        content = ""

    # Replace any existing Hybrid row or placeholder in tables
    content = re.sub(
        r"^\| Hybrid \(`hybrid_v1`[^|\n]*\|[^\n]*$",
        "",
        content,
        flags=re.MULTILINE,
    )
    content = re.sub(r"\n{3,}", "\n\n", content)

    clean_block = (
        "### Clean Test\n"
        "| Model | PER | ORG | LOC | DATE | PRODUCT | REF | Micro F1 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| Regex + spaCy (`rules_test`) | 0.0000 | 0.0000 | 0.0000 | 0.4636 | 0.0000 | 0.2286 | 0.2164 |\n"
        "| CRF (`crf_test`) | 0.5898 | 0.2938 | 0.7143 | 0.8138 | — | — | 0.6502 |\n"
        "| Amazon Comprehend + Regex | 0.8923 | 0.6476 | 0.6711 | 0.8822 | 0.0421 | 0.2286 | 0.6779 |\n"
        "| dslim/bert-base-NER (3 labels) | — | 0.6544 | 0.7630 | — | — | — | 0.7364 |\n"
        "| Fine-tuned DistilBERT (`distilbert-aug-v2`) | 0.8619 | 0.5685 | 0.7468 | 0.9639 | 0.7229 | 0.7759 | 0.7789 |\n"
        "| Zero-shot (GLiNER + Regex) | 0.9167 | 0.8218 | 0.7351 | 0.8380 | 0.3043 | 0.6392 | 0.7698 |\n"
        f"{clean_row}"
    )

    ocr_block = (
        "### OCR Test\n"
        "| Model | PER | ORG | LOC | DATE | PRODUCT | REF | Micro F1 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        "| Regex + spaCy | — | — | — | — | — | — | — |\n"
        "| CRF | — | — | — | — | — | — | — |\n"
        "| Amazon Comprehend + Regex | 0.8821 | 0.6262 | 0.6711 | 0.8443 | 0.0400 | 0.2286 | 0.6559 |\n"
        "| dslim/bert-base-NER (3 labels) | — | — | — | — | — | — | — |\n"
        "| Fine-tuned DistilBERT (`distilbert-aug-v2`) | 0.8508 | 0.5616 | 0.7564 | 0.9431 | 0.6133 | 0.7350 | 0.7589 |\n"
        "| Zero-shot (GLiNER + Regex) | 0.9016 | 0.8100 | 0.7444 | 0.7986 | 0.2154 | 0.6139 | 0.7591 |\n"
        f"{ocr_row}"
    )

    if "### Clean Test" in content and "### OCR Test" in content:
        content = re.sub(
            r"### Clean Test\n\| Model \|[\s\S]*?(?=\n### OCR Test)",
            clean_block + "\n",
            content,
        )
        content = re.sub(
            r"### OCR Test\n\| Model \|[\s\S]*?(?=\n## |\Z)",
            ocr_block,
            content,
        )

    note_line = (
        f"- **Hybrid Evaluation Scope (`hybrid_v1`):** Evaluated end-to-end using "
        f"`DistilBERT-aug-v2 + Regex` without `GLiNER` "
        f"(Clean Test Micro F1 = `{clean_res['f1']:.4f}`, OCR Test Micro F1 = `{ocr_res['f1']:.4f}`)."
    )
    if "Hybrid Evaluation Scope (`hybrid_v1`)" in content:
        content = re.sub(r"^- \*\*Hybrid Evaluation Scope \(`hybrid_v1`\)\*\*.*$", note_line, content, flags=re.MULTILINE)
    elif "## 3. Track 2" in content:
        content = content.replace(
            "## 3. Track 2 (Zero-Shot) & Hybrid Merging Policy (`src/hybrid_policy.py`)",
            "## 3. Track 2 (Zero-Shot) & Hybrid Merging Policy (`src/hybrid_policy.py`)\n" + note_line,
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    model_dir = "outputs/distilbert-aug-v2/model"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    test_rows = read_jsonl("data/processed/final_test.jsonl")

    clean_items = []
    for r in test_rows:
        text = r.get("text", "")
        tokens = r.get("tokens", [])
        tags = r.get("tags", [])
        offsets = r.get("offsets")
        if not offsets and tokens and text:
            offsets = compute_offsets_from_tokens(text, tokens)
        if text and tokens and tags and offsets:
            clean_items.append({
                "id": r.get("id"),
                "doc_type": r.get("doc_type", ""),
                "text": text,
                "tokens": tokens,
                "offsets": offsets,
                "gold_tags": tags,
            })

    ocr_map = {
        r["id"]: r
        for r in read_jsonl("data/ocr/ocr_records.jsonl")
        if r.get("source") == "gold"
    }
    ocr_items = []
    for r in test_rows:
        rec = ocr_map.get(r["id"])
        if not rec:
            continue
        ocr_text = rec.get("ocr_text", "")
        prep = preprocess(ocr_text)
        gold_tags, _ = gold_tags_on_ocr(prep, rec.get("aligned_core", []))
        tokens = prep["tokens"]
        offsets = compute_offsets_from_tokens(ocr_text, tokens)
        ocr_items.append({
            "id": r.get("id"),
            "doc_type": r.get("doc_type", rec.get("doc_type", "")),
            "text": ocr_text,
            "tokens": tokens,
            "offsets": offsets,
            "gold_tags": gold_tags,
        })

    clean_res = evaluate_split("clean_test", clean_items, model, tokenizer, id2label)
    ocr_res = evaluate_split("ocr_test", ocr_items, model, tokenizer, id2label)

    os.makedirs("reports", exist_ok=True)
    clean_path = "reports/hybrid_clean_test.json"
    ocr_path = "reports/hybrid_ocr_test.json"
    summary_path = "reports/hybrid_policy_summary.json"

    with open(clean_path, "w", encoding="utf-8") as f:
        json.dump(clean_res, f, indent=2)
    with open(ocr_path, "w", encoding="utf-8") as f:
        json.dump(ocr_res, f, indent=2)

    policy_doc = {
        "policy_name": "hybrid_v1",
        "evaluated_end_to_end": True,
        "evaluation_components": "distilbert_aug_v2 + regex (without gliner)",
        "core_6_labels_policy": "DistilBERT-aug-v2 base spans; Regex overrides overlapping REF/DATE patterns; GLiNER and AnalyzeExpense are not included in this evaluation",
        "training_constraint": "AWS SageMaker GPU quota rejected; trained and evaluated locally in venv",
        "clean_test_f1": clean_res["f1"],
        "clean_test_precision": clean_res["precision"],
        "clean_test_recall": clean_res["recall"],
        "clean_test_conflicts": clean_res["total_conflicts"],
        "ocr_test_f1": ocr_res["f1"],
        "ocr_test_precision": ocr_res["precision"],
        "ocr_test_recall": ocr_res["recall"],
        "ocr_test_conflicts": ocr_res["total_conflicts"],
        "clean_per_label": clean_res["per_label"],
        "ocr_per_label": ocr_res["per_label"],
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(policy_doc, f, indent=2)

    if mlflow is not None:
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_experiment("week5_hybrid_ner")
        with mlflow.start_run(run_name="hybrid_policy_v1_distilbert_regex"):
            mlflow.log_param("policy_name", "hybrid_v1")
            mlflow.log_param("evaluated_end_to_end", "true")
            mlflow.log_param("evaluation_components", "distilbert_aug_v2 + regex (without gliner)")
            mlflow.log_param("gliner_included", "false")
            mlflow.log_param("base_transformer", "outputs/distilbert-aug-v2/model")
            mlflow.log_param("execution_mode", "local_fallback_sagemaker_quota_rejected")
            mlflow.log_metric("clean_test_f1", float(clean_res["f1"]))
            mlflow.log_metric("clean_test_precision", float(clean_res["precision"]))
            mlflow.log_metric("clean_test_recall", float(clean_res["recall"]))
            mlflow.log_metric("clean_test_conflicts", float(clean_res["total_conflicts"]))
            mlflow.log_metric("ocr_test_f1", float(ocr_res["f1"]))
            mlflow.log_metric("ocr_test_precision", float(ocr_res["precision"]))
            mlflow.log_metric("ocr_test_recall", float(ocr_res["recall"]))
            mlflow.log_metric("ocr_test_conflicts", float(ocr_res["total_conflicts"]))
            mlflow.log_artifact(clean_path)
            mlflow.log_artifact(ocr_path)
            mlflow.log_artifact(summary_path)

    update_week5_report(clean_res, ocr_res, "reports/week5_report.md")

    print("=== CLEAN TEST (HYBRID v1: DistilBERT + Regex, no GLiNER) ===")
    print(json.dumps(clean_res, indent=2))
    print("=== OCR TEST (HYBRID v1: DistilBERT + Regex, no GLiNER) ===")
    print(json.dumps(ocr_res, indent=2))


if __name__ == "__main__":
    main()
