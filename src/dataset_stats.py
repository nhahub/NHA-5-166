import json
import os
import statistics
from collections import Counter

import gold
import preprocessing

TRAIN_TEMPLATES = {
    "invoice": {"inv_a", "inv_b", "inv_c", "inv_d", "inv_e", "inv_f", "inv_g"},
    "purchase_order": {"po_a", "po_b", "po_c", "po_d", "po_e", "po_f", "po_g"},
    "email": {"em_a", "em_b", "em_c", "em_d", "em_e", "em_f", "em_g"},
    "cv": {"cv_a", "cv_b", "cv_c", "cv_d", "cv_e", "cv_f", "cv_g"},
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_conll(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"# id={r['id']} doc_type={r['doc_type']} template={r['template']}\n")
            for tok, pos, tag in zip(r["tokens"], r["pos"], r["tags"]):
                f.write(f"{tok}\t{pos}\t{tag}\n")
            f.write("\n")


def summarize(name, rows):
    lens = [len(r["tokens"]) for r in rows]
    types = Counter(r["doc_type"] for r in rows)
    core = Counter(
        t[2:]
        for r in rows
        for t in r["tags"]
        if t.startswith("B-") and t[2:] in gold.CORE_LABELS
    )
    return {
        "split": name,
        "docs": len(rows),
        "by_type": dict(types),
        "core_entities": dict(core),
        "tokens_mean": round(statistics.mean(lens), 1) if lens else 0,
        "tokens_max": max(lens) if lens else 0,
        "over_128": sum(n > 128 for n in lens),
        "over_256": sum(n > 256 for n in lens),
    }


def main():
    syn_train = read_jsonl("data/processed/train_prep.jsonl")
    syn_val = read_jsonl("data/processed/val_prep.jsonl")
    combined_syn = [r for r in syn_train + syn_val if r["template"] != "gold"]

    train_rows = [r for r in combined_syn if r["template"] in TRAIN_TEMPLATES.get(r["doc_type"], set())]
    val_rows = [r for r in combined_syn if r["template"] not in TRAIN_TEMPLATES.get(r["doc_type"], set())]
    test_rows = [preprocessing.preprocess_labeled(d) for d in gold.load_gold("gold")]

    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        write_jsonl(f"data/processed/final_{split_name}.jsonl", rows)
        write_conll(f"data/processed/final_{split_name}.conll", rows)

    stats = {
        "train": summarize("train", train_rows),
        "val": summarize("val", val_rows),
        "test": summarize("test", test_rows),
    }
    stats_path = "data/processed/dataset_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    for k, s in stats.items():
        print(k, "docs:", s["docs"], "| types:", s["by_type"], "| >128:", s["over_128"], "| >256:", s["over_256"])
        print("  core:", s["core_entities"])


if __name__ == "__main__":
    main()