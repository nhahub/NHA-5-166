import json
import os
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

model_dir = "outputs/distilbert-aug-v2/model"
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
id2label = {int(k): v for k, v in model.config.id2label.items()}

gold_rows = read_jsonl("data/processed/final_test.jsonl")
ocr_map = {
    r["id"]: r
    for r in read_jsonl("data/ocr/ocr_records.jsonl")
    if r.get("source") == "gold"
}

y_true = []
y_pred = []

with torch.no_grad():
    for row in gold_rows:
        rec = ocr_map.get(row["id"])
        if not rec:
            continue
        prep = preprocess(rec["ocr_text"])
        gold_tags, _ = gold_tags_on_ocr(prep, rec.get("aligned_core", []))
        enc = tokenizer(
            [prep["tokens"]],
            is_split_into_words=True,
            truncation=True,
            max_length=256,
            padding=True,
            return_tensors="pt",
        )
        logits = model(**enc).logits.cpu().numpy()
        pred_ids = np.argmax(logits, axis=-1)[0]
        pred_tags = align_word_predictions(
            enc.word_ids(0), pred_ids, id2label, len(prep["tokens"])
        )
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

out = {
    "model_dir": model_dir,
    "split": "ocr_test",
    "samples": len(y_true),
    "precision": float(precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
    "recall": float(recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
    "f1": float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
    "per_label": per_label,
}

os.makedirs("reports", exist_ok=True)
with open("reports/distilbert_aug_v2_ocr_test.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print(json.dumps(out, indent=2))
