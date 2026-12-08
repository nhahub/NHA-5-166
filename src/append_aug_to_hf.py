import argparse
import json
import os
import shutil

from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_row(row: dict, tokenizer, label2id: dict[str, int]) -> dict:
    tokens = row["tokens"]
    tags = row["tags"]
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=256,
    )
    word_ids = enc.word_ids()
    labels = []
    prev_word_id = None
    for word_id in word_ids:
        if word_id is None:
            labels.append(-100)
        elif word_id != prev_word_id:
            labels.append(label2id[tags[word_id]])
        else:
            tag = tags[word_id]
            if tag.startswith("B-"):
                i_tag = "I-" + tag[2:]
                labels.append(label2id.get(i_tag, label2id[tag]))
            else:
                labels.append(label2id[tag])
        prev_word_id = word_id

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-hf-dir", default="data/hf_dataset")
    parser.add_argument("--dst-hf-dir", default="data/hf_dataset_aug")
    parser.add_argument("--aug-jsonl", default="data/processed/final_train_aug.jsonl")
    parser.add_argument("--base-count", type=int, default=1600)
    parser.add_argument("--model-name", default="distilbert-base-cased")
    args = parser.parse_args()

    if os.path.exists(args.dst_hf_dir):
        shutil.rmtree(args.dst_hf_dir)
    shutil.copytree(args.src_hf_dir, args.dst_hf_dir)

    meta_path = os.path.join(args.dst_hf_dir, "metadata.json")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    label2id = {k: int(v) for k, v in meta["label2id"].items()}

    all_rows = read_jsonl(args.aug_jsonl)
    new_rows = all_rows[args.base_count :]
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    encoded_new = [encode_row(r, tokenizer, label2id) for r in new_rows]
    ds = load_from_disk(args.dst_hf_dir)
    extra_ds = Dataset.from_list(encoded_new)

    train_cols = ds["train"].column_names
    n_extra = len(extra_ds)
    base_len = len(ds["train"])

    merged_dict = {}
    for col in train_cols:
        if col in extra_ds.column_names:
            merged_dict[col] = list(ds["train"][col]) + list(extra_ds[col])
        elif col == "id":
            merged_dict[col] = list(ds["train"][col]) + list(range(base_len, base_len + n_extra))
        else:
            default_val = ds["train"][col][0] if base_len > 0 else ""
            merged_dict[col] = list(ds["train"][col]) + [default_val] * n_extra

    ds["train"] = Dataset.from_dict(merged_dict)

    tmp_dir = args.dst_hf_dir + "_tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    ds.save_to_disk(tmp_dir)

    shutil.copy2(meta_path, os.path.join(tmp_dir, "metadata.json"))
    shutil.rmtree(args.dst_hf_dir)
    os.rename(tmp_dir, args.dst_hf_dir)

    print(f"Appended {n_extra} augmented samples. New train size: {len(ds['train'])}")


if __name__ == "__main__":
    main()