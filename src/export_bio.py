import argparse
import json
import statistics
from collections import Counter

from bio import to_bio

parser = argparse.ArgumentParser()
parser.add_argument("--inp", default="data/synthetic/batch1.jsonl")
parser.add_argument("--out", default="data/processed/batch1_bio.jsonl")
args = parser.parse_args()

rows = []
bad = 0
with open(args.inp, encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        o = to_bio(d)
        bad += len(o["bad"])
        rows.append({
            "id": d["id"],
            "doc_type": d["doc_type"],
            "template": d["template"],
            "tokens": o["tokens"],
            "offsets": o["offsets"],
            "tags": o["tags"],
        })

with open(args.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

lengths = [len(r["tokens"]) for r in rows]
print(len(rows), "documents ->", args.out, "| bad entities:", bad)
print("tokens: mean", round(statistics.mean(lengths)), "max", max(lengths))
print("over 128:", sum(n > 128 for n in lengths), "| over 256:", sum(n > 256 for n in lengths))
print(Counter(r["template"] for r in rows))
print(Counter(t[2:] for r in rows for t in r["tags"] if t.startswith("B-")))