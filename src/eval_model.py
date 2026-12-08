import argparse
import json
import os
import numpy as np
from datasets import Dataset
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from transformers import AutoModelForTokenClassification, AutoTokenizer, Trainer, TrainingArguments


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def align_word_predictions(word_ids, pred_label_ids, id2label: dict[int, str], num_words: int) -> list[str]:
    aligned: list[str] = []
    prev_w = None
    seen_w: set[int] = set()

    for w_id, p_id in zip(word_ids, pred_label_ids):
        if w_id is None or w_id == prev_w:
            continue
        tag = id2label[int(p_id)]
        if tag.startswith("B-") and w_id in seen_w:
            tag = "I-" + tag[2:]
        seen_w.add(w_id)
        aligned.append(tag)
        prev_w = w_id

    if len(aligned) < num_words:
        aligned.extend(["O"] * (num_words - len(aligned)))
    elif len(aligned) > num_words:
        aligned = aligned[:num_words]
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained token classification model")
    parser.add_argument("--model-dir", default="outputs/distilbert-aug-v2/model")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", default="reports/distilbert_full_val.json")
    args = parser.parse_args()

    data_path = (
        "data/processed/final_val.jsonl"
        if args.split == "validation"
        else "data/processed/final_test.jsonl"
    )
    rows = read_jsonl(data_path)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    tokens_batch = [r["tokens"] for r in rows]
    enc = tokenizer(
        tokens_batch,
        is_split_into_words=True,
        truncation=True,
        max_length=256,
        padding=True,
        return_tensors="pt",
    )

    hf_eval = Dataset.from_dict({
        "input_ids": enc["input_ids"].tolist(),
        "attention_mask": enc["attention_mask"].tolist(),
    })

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="outputs/eval_tmp",
            per_device_eval_batch_size=args.batch_size,
            report_to="none",
        ),
    )

    pred_out = trainer.predict(hf_eval)
    pred_ids_batch = np.argmax(pred_out.predictions, axis=-1)

    y_true: list[list[str]] = []
    y_pred: list[list[str]] = []

    for idx, row in enumerate(rows):
        n_words = len(row["tokens"])
        gold_tags = (row["tags"] + ["O"] * n_words)[:n_words]
        w_ids = enc.word_ids(batch_index=idx)
        pred_tags = align_word_predictions(w_ids, pred_ids_batch[idx], id2label, n_words)

        y_true.append(gold_tags)
        y_pred.append(pred_tags)

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, zero_division=0
    )

    per_label = {}
    for label_name, metrics in report.items():
        if isinstance(metrics, dict):
            per_label[label_name] = {
                mk: (int(mv) if mk == "support" else float(mv))
                for mk, mv in metrics.items()
            }

    summary = {
        "model_dir": args.model_dir,
        "split": args.split,
        "samples": len(rows),
        "precision": float(precision_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, mode="strict", scheme=IOB2, zero_division=0)),
        "per_label": per_label,
    }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved -> {args.out}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()