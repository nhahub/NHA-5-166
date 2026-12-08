import json
import hashlib
from collections import Counter


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_data_leakage():
    split_paths = {
        "train": "data/processed/final_train.jsonl",
        "val": "data/processed/final_val.jsonl",
        "test": "data/processed/final_test.jsonl",
    }

    split_data = {}

    for name, path in split_paths.items():
        rows = read_jsonl(path)

        ids = [str(row["id"]) for row in rows]

        text_hashes = [
            hashlib.sha256(
                " ".join(row["tokens"]).lower().split().__str__().encode("utf-8")
            ).hexdigest()
            for row in rows
        ]

        split_data[name] = {
            "ids": set(ids),
            "hashes": set(text_hashes),
        }

        print(f"\n{name.upper()}:")
        print(f"  Documents: {len(rows)}")
        print(f"  Duplicate IDs within split: {len(ids) - len(set(ids))}")
        print(
            f"  Duplicate texts within split: "
            f"{len(text_hashes) - len(set(text_hashes))}"
        )

    print("\n=== Cross-split leakage check ===")

    for first, second in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    ]:
        common_ids = split_data[first]["ids"] & split_data[second]["ids"]
        common_texts = (
            split_data[first]["hashes"] & split_data[second]["hashes"]
        )

        print(f"\n{first} vs {second}:")
        print(f"  Shared IDs: {len(common_ids)}")
        print(f"  Identical normalized texts: {len(common_texts)}")


def inspect_split(name: str, path: str) -> None:
    rows = read_jsonl(path)
    lengths = [len(r["tokens"]) for r in rows]
    label_counts = Counter()
    entity_lengths = Counter()
    sample_texts = []

    for idx, r in enumerate(rows):
        tokens = r["tokens"]
        tags = r["tags"]
        if idx < 2:
            sample_texts.append(" ".join(tokens[:30]))

        i = 0
        n = min(len(tokens), len(tags))
        while i < n:
            t = tags[i]
            if t.startswith("B-"):
                lbl = t[2:]
                span_len = 1
                j = i + 1
                while j < n and tags[j] == f"I-{lbl}":
                    span_len += 1
                    j += 1
                label_counts[lbl] += 1
                entity_lengths[(lbl, span_len)] += 1
                i = j
            else:
                i += 1

    avg_len = sum(lengths) / max(1, len(lengths))
    max_len = max(lengths) if lengths else 0
    print(f"=== Split: {name} ({path}) ===")
    print(f"  Docs: {len(rows)} | Avg tokens: {avg_len:.1f} | Max tokens: {max_len}")
    print(f"  Entities per doc (avg): {sum(label_counts.values()) / max(1, len(rows)):.2f}")
    print(f"  Entity counts: {dict(sorted(label_counts.items()))}")

    for lbl in ["ORG", "LOC", "PRODUCT"]:
        lens_for_lbl = {k[1]: v for k, v in entity_lengths.items() if k[0] == lbl}
        print(f"  Span lengths for {lbl}: {dict(sorted(lens_for_lbl.items()))}")

    for s_idx, s_txt in enumerate(sample_texts):
        print(f"  Sample {s_idx} start: {s_txt}")
    print()


def main():
    splits = [
        ("train", "data/processed/final_train.jsonl"),
        ("val", "data/processed/final_val.jsonl"),
        ("test", "data/processed/final_test.jsonl"),
    ]
    for name, path in splits:
        inspect_split(name, path)

    check_data_leakage()

if __name__ == "__main__":
    main()