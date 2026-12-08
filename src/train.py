import argparse
import json
import os
import boto3
import numpy as np
from datasets import load_from_disk
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from seqeval.scheme import IOB2
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)


def download_from_s3(bucket: str, prefix: str, local_dir: str) -> str:
    s3 = boto3.client("s3")
    clean_prefix = prefix.strip("/")
    paginator = s3.get_paginator("list_objects_v2")
    found = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=clean_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            rel = key[len(clean_prefix):].lstrip("/")
            dest = os.path.join(local_dir, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            s3.download_file(bucket, key, dest)
            found += 1
    if found == 0:
        raise FileNotFoundError(f"No files found at s3://{bucket}/{clean_prefix}")
    return local_dir


def resolve_dataset_dir(args) -> str:
    if args.s3_bucket:
        target = args.local_data_dir or "data/s3_hf_dataset"
        return download_from_s3(args.s3_bucket, args.s3_prefix, target)
    return args.local_data_dir or "data/hf_dataset"


def build_metrics_fn(id2label: dict[int, str]):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        true_seqs = []
        pred_seqs = []

        for pred_row, label_row in zip(preds, labels):
            cur_true = []
            cur_pred = []
            for p_id, l_id in zip(pred_row, label_row):
                if l_id == -100:
                    continue
                cur_true.append(id2label[int(l_id)])
                cur_pred.append(id2label[int(p_id)])
            true_seqs.append(cur_true)
            pred_seqs.append(cur_pred)

        return {
            "precision": float(precision_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2)),
            "recall": float(recall_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2)),
            "f1": float(f1_score(true_seqs, pred_seqs, mode="strict", scheme=IOB2)),
        }

    return compute_metrics


def main():
    parser = argparse.ArgumentParser(description="Train DistilBERT token classifier")
    parser.add_argument("--model-name", default="distilbert-base-cased")
    parser.add_argument("--local-data-dir", default="data/hf_dataset")
    parser.add_argument("--s3-bucket", default="")
    parser.add_argument("--s3-prefix", default="doc-entity-extraction/week5/hf_dataset")
    parser.add_argument("--output-dir", default="outputs/distilbert-smoke")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args()

    ds_dir = resolve_dataset_dir(args)
    meta_path = os.path.join(ds_dir, "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    label2id = {k: int(v) for k, v in meta["label2id"].items()}
    id2label = {int(k): v for k, v in meta["id2label"].items()}

    ds = load_from_disk(ds_dir)
    train_ds = ds["train"]
    val_ds = ds["validation"]

    if args.max_train_samples > 0:
        train_ds = train_ds.select(range(min(args.max_train_samples, len(train_ds))))
    if args.max_val_samples > 0:
        val_ds = val_ds.select(range(min(args.max_val_samples, len(val_ds))))

    keep_cols = {"input_ids", "attention_mask", "labels"}
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
    )

    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=build_metrics_fn(id2label),
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    os.makedirs(args.output_dir, exist_ok=True)
    trainer.save_model(os.path.join(args.output_dir, "model"))

    clean_metrics = {
        k.replace("eval_", ""): float(v)
        for k, v in eval_metrics.items()
        if isinstance(v, (int, float, np.number))
    }
    clean_metrics["train_samples"] = len(train_ds)
    clean_metrics["val_samples"] = len(val_ds)

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(clean_metrics, f, indent=2)

    print("Saved model & metrics ->", args.output_dir)
    print(json.dumps(clean_metrics, indent=2))


if __name__ == "__main__":
    main()