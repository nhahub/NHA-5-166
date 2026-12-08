import argparse
import json
from collections import Counter

import preprocessing

parser = argparse.ArgumentParser()
parser.add_argument("--inp", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

keys = ("id", "doc_type", "template", "text", "tokens", "offsets", "tags", "pos", "tag")
rows = []
dropped = 0
bad = 0
with open(args.inp, encoding="utf-8") as f:
    for line in f:
        out = preprocessing.preprocess_labeled(json.loads(line))
        dropped += out["dropped"]
        bad += len(out["bad"])
        rows.append({k: out[k] for k in keys})

with open(args.out, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

n_tokens = sum(len(r["tokens"]) for r in rows)
n_entity_tokens = sum(1 for r in rows for t in r["tags"] if t != "O")
print(len(rows), "documents ->", args.out, "| dropped:", dropped, "| bad:", bad)
print("tokens:", n_tokens, "| entity tokens:", n_entity_tokens, "(", round(100 * n_entity_tokens / n_tokens, 1), "% )")
print(Counter(p for r in rows for p in r["pos"]).most_common(8))