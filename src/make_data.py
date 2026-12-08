import argparse
import json
import os
from collections import Counter

import generator

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--split", default="all", choices=["all", "train", "val"])
parser.add_argument("--out", default="data/synthetic/sample.jsonl")
args = parser.parse_args()

docs = generator.generate_batch(args.n, args.seed, args.split)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

print(len(docs), "documents ->", args.out)
print(Counter(d["doc_type"] for d in docs))
print(Counter(d["template"] for d in docs))
print(Counter(e["label"] for d in docs for e in d["core"]))
print(Counter(e["label"] for d in docs for e in d["extra"]))