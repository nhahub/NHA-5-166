import json
import os
import random
from collections import defaultdict

import sklearn_crfsuite
from train_crf import read_jsonl, doc_to_features, evaluate_predictions

TRAIN = "data/processed/final_train.jsonl"
VAL = "data/processed/final_val.jsonl"
OUT = "reports/ablation_crf.json"


def train_and_score(train_rows, val_rows):
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=0.1,
        c2=0.1,
        max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit([doc_to_features(r) for r in train_rows], [r["tags"] for r in train_rows])
    preds = crf.predict([doc_to_features(r) for r in val_rows])
    return evaluate_predictions(val_rows, preds)


def subsample(rows, frac, seed=42):
    rng = random.Random(seed)
    return rng.sample(rows, int(len(rows) * frac))


def limit_templates(rows, k, seed=42):
    rng = random.Random(seed)
    templates = defaultdict(set)
    for r in rows:
        templates[r["doc_type"]].add(r["template"])
    keep = {}
    for doc_type, names in templates.items():
        names = sorted(names)
        keep[doc_type] = set(rng.sample(names, min(k, len(names))))
    return [r for r in rows if r["template"] in keep[r["doc_type"]]], keep


def main():
    train_rows = read_jsonl(TRAIN)
    val_rows = read_jsonl(VAL)
    results = {"data_size": {}, "templates": {}}

    for frac in (0.25, 0.5, 1.0):
        subset = subsample(train_rows, frac)
        metrics = train_and_score(subset, val_rows)
        results["data_size"][f"{int(frac * 100)}%"] = {"train_rows": len(subset), **metrics}
        print(f"Data {int(frac * 100)}% ({len(subset)} rows):", metrics)

    for k in (3, 7):
        subset, keep = limit_templates(train_rows, k)
        metrics = train_and_score(subset, val_rows)
        counts = {dt: len(names) for dt, names in keep.items()}
        results["templates"][f"{k}_per_type"] = {
            "train_rows": len(subset),
            "templates_per_type": counts,
            **metrics,
        }
        print(f"Templates {k}/type ({len(subset)} rows):", metrics)
        print("  templates per type:", counts)

    os.makedirs("reports", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved ->", OUT)


if __name__ == "__main__":
    main()