import json
import os
import sys
from collections import Counter

import gold
import preprocessing

TARGET_DOCS = 20
TARGET_EXTRAS = 10
KEYS = ("id", "doc_type", "template", "has_extras", "text", "core", "extra", "tokens", "offsets", "tags", "pos", "tag")

docs = gold.load_gold("gold")
rows = []
problems = []
for d in docs:
    out = preprocessing.preprocess_labeled(d)
    if out["text"] != d["text"] or out["dropped"]:
        problems.append((d["id"], "text changed by cleaning (extra spaces or odd characters)"))
    for sp in out["bad"]:
        problems.append((d["id"], f"span not aligned to tokens: {sp['text']!r} ({sp['label']})"))
    rows.append(out)

if problems:
    for pid, msg in problems:
        print("PROBLEM", pid, msg)
    sys.exit(1)

os.makedirs("data/gold", exist_ok=True)
with open("data/gold/gold.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({k: r[k] for k in KEYS}, ensure_ascii=False) + "\n")

print(len(rows), "documents -> data/gold/gold.jsonl")
for doc_type in gold.DOC_TYPES:
    sub = [r for r in rows if r["doc_type"] == doc_type]
    print(f"{doc_type}: {len(sub)}/{TARGET_DOCS} | with extras {sum(r['has_extras'] for r in sub)}/{TARGET_EXTRAS}")
core_counts = Counter(e["label"] for r in rows for e in r["core"])
print("core:", dict(core_counts))
print("extra:", dict(Counter(e["label"] for r in rows for e in r["extra"])))

train_path = "data/synthetic/train.jsonl"
if os.path.exists(train_path):
    seen = {}
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            for e in json.loads(line)["core"]:
                seen.setdefault(e["label"], set()).add(e["text"])
    for label in sorted(core_counts):
        texts = [e["text"] for r in rows for e in r["core"] if e["label"] == label]
        hit = sum(t in seen.get(label, set()) for t in texts)
        print(f"{label}: seen in train {hit}/{len(texts)}")