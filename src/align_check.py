import json
from collections import Counter

from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr, core_only
from gold import CORE_LABELS


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def spans(tags):
    out, cur, start = set(), None, None
    for i, t in enumerate(tags + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and t[2:] != cur):
            if cur is not None:
                out.add((cur, start, i - 1))
            cur, start = (t[2:], i) if t.startswith(("B-", "I-")) else (None, None)
    return out


rows = read_jsonl("data/processed/final_test.jsonl")
ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}

total_gold = 0
lost = Counter()
near_pipe = Counter()
examples = []

for row in rows:
    rec = ocr[row["id"]]
    prep = preprocess(rec["ocr_text"])
    gold_tags, _ = gold_tags_on_ocr(prep, rec["aligned_core"])
    gold = {s for s in spans(core_only(gold_tags)) if s[0] in CORE_LABELS}
    total_gold += len(gold)
    if not gold:
        continue
    toks = prep["tokens"]
    for label, s, e in gold:
        text = " ".join(toks[s:e + 1])
        if len(toks[s:e + 1]) == 0:
            lost[label] += 1
            continue
        pipe_near = any("|" in t or t.lower() == "i" for t in toks[max(0, s - 2):e + 3])
        if pipe_near:
            near_pipe[label] += 1
        if len(examples) < 12 and pipe_near:
            examples.append((row["id"], label, text))

print("Gold spans in OCR key:", total_gold)
print("Gold spans with a pipe or stray 'i' within 2 tokens:", sum(near_pipe.values()))
for label in sorted(near_pipe):
    print(f"  {label:<10}{near_pipe[label]}")
print("\nExamples:")
for doc_id, label, text in examples:
    print(f"  {doc_id} [{label}] '{text}'")