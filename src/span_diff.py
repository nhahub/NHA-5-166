import json
from collections import Counter

from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr, core_only
from gold import CORE_LABELS


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def spans(tokens, tags):
    out = set()
    cur, start = None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != cur):
            if cur is not None and cur in CORE_LABELS:
                out.add((cur, " ".join(tokens[start:i])))
            cur, start = (t[2:], i) if t.startswith(("B-", "I-")) else (None, None)
    return out


rows = read_jsonl("data/processed/final_test.jsonl")
ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}

missing = Counter()
extra = Counter()
lines = []

for row in rows:
    clean = spans(row["tokens"], core_only(row["tags"]))
    rec = ocr[row["id"]]
    prep = preprocess(rec["ocr_text"])
    gold_tags, _ = gold_tags_on_ocr(prep, rec["aligned_core"])
    on_ocr = spans(prep["tokens"], core_only(gold_tags))
    for label, text in clean - on_ocr:
        missing[label] += 1
        lines.append(f"  {row['id']} MISSING [{label}] clean '{text}'")
    for label, text in on_ocr - clean:
        extra[label] += 1
        lines.append(f"  {row['id']} CHANGED [{label}] ocr '{text}'")

print("Clean spans not matched in OCR, by label:")
for label in sorted(missing):
    print(f"  {label:<10}{missing[label]}")
print("OCR spans not in clean, by label:")
for label in sorted(extra):
    print(f"  {label:<10}{extra[label]}")
print("\nFirst 40 differences:")
for line in lines[:40]:
    print(line)