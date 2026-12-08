import json
import os
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-cased"
MAX_LENGTH = 256
STRIDE = 64
OUT_DIR = "data/hf_dataset"

LABEL_LIST = [
    "O",
    "B-DATE", "I-DATE",
    "B-LOC", "I-LOC",
    "B-ORG", "I-ORG",
    "B-PER", "I-PER",
    "B-PRODUCT", "I-PRODUCT",
    "B-REF", "I-REF",
]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for i, label in enumerate(LABEL_LIST)}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_raw_dataset():
    train_rows = load_jsonl("data/processed/final_train.jsonl")
    val_rows = load_jsonl("data/processed/final_val.jsonl")

    def to_records(rows):
        return [
            {
                "id": str(r["id"]),
                "doc_type": r["doc_type"],
                "tokens": r["tokens"],
                "ner_tags": [LABEL2ID[t] for t in r["tags"]],
            }
            for r in rows
        ]

    return DatasetDict({
        "train": Dataset.from_list(to_records(train_rows)),
        "validation": Dataset.from_list(to_records(val_rows)),
    })


def tokenize_and_align(batch, tokenizer):
    tokenized = tokenizer(
        batch["tokens"],
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LENGTH,
        stride=STRIDE,
        return_overflowing_tokens=True,
    )

    aligned_labels = []
    doc_ids = []
    doc_types = []

    num_chunks = len(tokenized["input_ids"])
    for i in range(num_chunks):
        word_ids = tokenized.word_ids(batch_index=i)
        sample_idx = tokenized["overflow_to_sample_mapping"][i]
        word_tags = [ID2LABEL[idx] for idx in batch["ner_tags"][sample_idx]]

        prev_word_id = None
        seen_words_in_doc = set()
        labels = []

        for w_id in word_ids:
            if w_id is None:
                labels.append(-100)
            elif w_id != prev_word_id:
                tag = word_tags[w_id]
                if tag.startswith("B-") and w_id in seen_words_in_doc:
                    tag = "I-" + tag[2:]
                seen_words_in_doc.add(w_id)
                labels.append(LABEL2ID[tag])
            else:
                labels.append(-100)
            prev_word_id = w_id

        aligned_labels.append(labels)
        doc_ids.append(batch["id"][sample_idx])
        doc_types.append(batch["doc_type"][sample_idx])

    tokenized["labels"] = aligned_labels
    tokenized["doc_id"] = doc_ids
    tokenized["doc_type"] = doc_types
    return tokenized


def main():
    raw_ds = build_raw_dataset()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    processed_ds = DatasetDict()
    for split_name, ds in raw_ds.items():
        processed_ds[split_name] = ds.map(
            lambda b: tokenize_and_align(b, tokenizer),
            batched=True,
            remove_columns=ds.column_names,
            desc=f"Tokenizing {split_name}",
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    processed_ds.save_to_disk(OUT_DIR)

    meta = {
        "model_name": MODEL_NAME,
        "max_length": MAX_LENGTH,
        "stride": STRIDE,
        "label_list": LABEL_LIST,
        "label2id": LABEL2ID,
        "id2label": ID2LABEL,
        "train_chunks": len(processed_ds["train"]),
        "validation_chunks": len(processed_ds["validation"]),
    }
    with open(os.path.join(OUT_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved HF dataset ->", OUT_DIR)
    print(f"Train docs: {len(raw_ds['train'])} -> chunks: {len(processed_ds['train'])}")
    print(f"Val   docs: {len(raw_ds['validation'])} -> chunks: {len(processed_ds['validation'])}")


if __name__ == "__main__":
    main()