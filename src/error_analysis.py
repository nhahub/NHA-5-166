import csv
import json
import os
from collections import Counter

import joblib

from gold import CORE_LABELS
from train_crf import doc_to_features, extract_spans_from_tags

CATEGORIES = ["boundary", "type_confusion", "missed", "spurious"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def overlaps(a, b):
    return a[1] <= b[2] and b[1] <= a[2]


def categorize(gold, pred):
    exact = gold & pred
    g_left = sorted(gold - pred)
    p_left = sorted(pred - gold)
    used = set()
    found = []
    for g in g_left:
        partner = None
        for p in p_left:
            if p not in used and overlaps(g, p):
                partner = p
                break
        if partner is None:
            found.append(("missed", g, None))
        else:
            used.add(partner)
            kind = "boundary" if partner[0] == g[0] else "type_confusion"
            found.append((kind, g, partner))
    for p in p_left:
        if p not in used:
            found.append(("spurious", None, p))
    return len(exact), found


def text_of(tokens, span):
    return " ".join(tokens[span[1]:span[2] + 1])


def main():
    rows = read_jsonl("data/processed/final_test.jsonl")
    crf = joblib.load("models/crf_model.joblib")
    preds = crf.predict([doc_to_features(r) for r in rows])

    records = []
    counts = Counter()
    per_label = Counter()
    pair_counts = Counter()
    for r, p_tags in zip(rows, preds):
        gold = {s for s in extract_spans_from_tags(r["tokens"], r["tags"]) if s[0] in CORE_LABELS}
        pred = {s for s in extract_spans_from_tags(r["tokens"], p_tags) if s[0] in CORE_LABELS}
        n_exact, found = categorize(gold, pred)
        counts["correct"] += n_exact
        for kind, g, p in found:
            counts[kind] += 1
            label = g[0] if g else p[0]
            per_label[(kind, label)] += 1
            if kind == "type_confusion":
                pair_counts[(g[0], p[0])] += 1
            records.append({
                "doc_id": r["id"],
                "doc_type": r["doc_type"],
                "category": kind,
                "gold_label": g[0] if g else "",
                "gold_text": text_of(r["tokens"], g) if g else "",
                "pred_label": p[0] if p else "",
                "pred_text": text_of(r["tokens"], p) if p else "",
            })

    os.makedirs("reports", exist_ok=True)
    with open("reports/error_analysis_clean.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    print("Overall (clean test):")
    print(f"  {'correct':<16}{counts['correct']:>6}")
    for k in CATEGORIES:
        print(f"  {k:<16}{counts[k]:>6}")
    print(f"  {'total errors':<16}{sum(counts[k] for k in CATEGORIES):>6}")

    print("\nErrors by label:")
    for label in sorted(CORE_LABELS):
        parts = "  ".join(f"{k}={per_label[(k, label)]}" for k in CATEGORIES)
        print(f"  {label:<10}{parts}")

    print("\nMost common label confusions (gold -> predicted):")
    for (g, p), n in pair_counts.most_common(5):
        print(f"  {g} -> {p}: {n}")

    print("\nExamples (3 per category):")
    seen = Counter()
    for rec in records:
        if seen[rec["category"]] >= 3:
            continue
        seen[rec["category"]] += 1
        print(f"  [{rec['category']}] gold {rec['gold_label']}: '{rec['gold_text']}' | predicted {rec['pred_label']}: '{rec['pred_text']}'")

    print("\nSaved -> reports/error_analysis_clean.csv")


if __name__ == "__main__":
    main()