import json
import os
import re
from collections import Counter

from gliner import GLiNER

from regex_rules import EMAIL_PATTERN, PHONE_PATTERN, TOTAL_PATTERN
from zero_shot_extractor import WORDINGS, DEFAULT_THRESHOLD, load_thresholds, validate
from zero_shot_ocr import grounded

CURRENCY_FIXED = re.compile(r"^(\$|€|£|USD|EUR|GBP|EGP|SAR|AED)$", re.IGNORECASE)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check(entity):
    text = entity["text"].strip()
    if EMAIL_PATTERN.fullmatch(text):
        return "email_looks_like_other_label"
    if CURRENCY_FIXED.fullmatch(text) or TOTAL_PATTERN.fullmatch(text):
        return "currency_looks_like_other_label"
    digits = re.sub(r"\D", "", text)
    if PHONE_PATTERN.fullmatch(text) and len(digits) >= 7 and entity["label"] != "REF":
        return "phone_looks_like_other_label"
    return None


def main():
    thresholds = load_thresholds()
    rows = read_jsonl("data/processed/final_test.jsonl")
    model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")

    reasons = Counter()
    examples = []
    kept_total = proposed_total = 0

    for r in rows:
        wordings = WORDINGS[r["doc_type"]]
        raw = model.predict_entities(r["text"], list(wordings), threshold=0.1)
        proposed = []
        for x in raw:
            core = wordings[x["label"]]
            if x["score"] >= thresholds.get(core, DEFAULT_THRESHOLD):
                proposed.append({"text": x["text"], "label": core, "start": x["start"], "end": x["end"]})

        kept, _ = validate(r["text"], proposed)
        proposed_total += len(proposed)
        for e in kept:
            kept_total += 1
            why = check(e)
            if why:
                reasons[why] += 1
                if len(examples) < 10:
                    examples.append((r["id"], e["label"], e["text"], why))

    print(f"Entities proposed (after existing validation): {proposed_total}")
    print(f"Entities kept by existing validation: {kept_total}")
    print(f"Rejected by new validators: {sum(reasons.values())}")
    for why, n in reasons.items():
        print(f"  {why}: {n}")
    if examples:
        print("\nExamples:")
        for doc_id, label, text, why in examples:
            print(f"  {doc_id} [{label}] '{text}' ({why})")

    os.makedirs("reports", exist_ok=True)
    with open("reports/regex_validators_test.json", "w", encoding="utf-8") as f:
        json.dump({"proposed": proposed_total, "kept_by_existing": kept_total,
                   "rejected_by_new": dict(reasons)}, f, indent=2, ensure_ascii=False)
    print("\nSaved -> reports/regex_validators_test.json")


if __name__ == "__main__":
    main()