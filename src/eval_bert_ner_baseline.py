import argparse
import json
import os
import numpy as np
from datasets import load_from_disk
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from transformers import AutoModelForTokenClassification, AutoTokenizer, Trainer, TrainingArguments

# نحول تصنيفات dslim/bert-base-NER المتاحة إلى نظام المشروع (PER, ORG, LOC فقط، والباقي O)
# ملاحظة: نقرأ label2id الفعلي من الموديل لضمان الدقة
SUPPORTED_CORE = {"PER", "ORG", "LOC"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def map_bert_ner_label(raw_label: str) -> str:
    if raw_label == "O" or "-" not in raw_label:
        return "O"
    prefix, ent = raw_label.split("-", 1)
    if ent in SUPPORTED_CORE:
        return f"{prefix}-{ent}"
    return "O"


def restrict_gold_to_per_org_loc(tags: list[str]) -> list[str]:
    out = []
    for t in tags:
        if t == "O" or "-" not in t:
            out.append("O")
        else:
            prefix, ent = t.split("-", 1)
            out.append(f"{prefix}-{ent}" if ent in SUPPORTED_CORE else "O")
    return out


def align_predictions_to_words(word_ids, pred_label_ids, model_id2label):
    aligned = []
    prev_w = None
    seen_w = set()
    for w_id, p_id in zip(word_ids, pred_label_ids):
        if w_id is None or w_id == prev_w:
            continue
        mapped = map_bert_ner_label(model_id2label[int(p_id)])
        if mapped.startswith("B-") and w_id in seen_w:
            mapped = "I-" + mapped[2:]
        seen_w.add(w_id)
        aligned.append(mapped)
        prev_w = w_id
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Experiment A: zero-shot/pretrained dslim/bert-base-NER baseline")
    parser.add_argument("--model-name", default="dslim/bert-base-NER")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", default="reports/exp_a_bert_base_ner.json")
    args = parser.parse_args()

    if args.split == "validation":
        rows = read_jsonl("data/processed/final_val.jsonl")
    else:
        rows = read_jsonl("data/processed/final_test.jsonl")

    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(args.model_name)
    model_id2label = {int(k): v for k, v in model.config.id2label.items()}

    tokens_batch = [r["tokens"] for r in rows]
    enc = tokenizer(
        tokens_batch,
        is_split_into_words=True,
        truncation=True,
        max_length=256,
        padding=True,
        return_tensors="pt",
    )

    # نجمع التنبؤات لكل مستند عبر دمج الـ word_ids الأول لكل كلمة
    from datasets import Dataset
    hf_eval = Dataset.from_dict({
        "input_ids": enc["input_ids"].tolist(),
        "attention_mask": enc["attention_mask"].tolist(),
    })

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="outputs/exp_a_tmp",
            per_device_eval_batch_size=args.batch_size,
            report_to="none",
        ),
    )

    pred_out = trainer.predict(hf_eval)
    pred_ids_batch = np.argmax(pred_out.predictions, axis=-1)

    y_true = []
    y_pred = []
    for idx, row in enumerate(rows):
        gold_restricted = restrict_gold_to_per_org_loc(row["tags"])
        w_ids = enc.word_ids(batch_index=idx)
        pred_words = align_predictions_to_words(w_ids, pred_ids_batch[idx], model_id2label)

        # مواءمة الطول مع عدد الكلمات في المستند
        n_words = len(row["tokens"])
        pred_words = (pred_words + ["O"] * n_words)[:n_words]
        gold_restricted = gold_restricted[:n_words]

        y_true.append(gold_restricted)
        y_pred.append(pred_words)

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )
    summary = {
        "model": args.model_name,
        "split": args.split,
        "samples": len(rows),
        "labels_evaluated": sorted(SUPPORTED_CORE),
        "precision": float(precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "per_label": {
            k: {
                mk: (int(mv) if mk == "support" else float(mv))
                for mk, mv in report[k].items()
            }
            for k in sorted(SUPPORTED_CORE)
            if k in report
        },
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved -> {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
    