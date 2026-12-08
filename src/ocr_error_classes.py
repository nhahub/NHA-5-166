import difflib
import json
import os
import string
from collections import Counter, defaultdict

O_ZERO = {("O", "0"), ("0", "O")}
L_ONE = {
    ("l", "1"), ("1", "l"), ("I", "1"), ("1", "I"),
    ("I", "l"), ("l", "I"), ("|", "l"), ("l", "|"),
    ("|", "1"), ("1", "|"), ("|", "I"), ("I", "|")
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def char_kind(a, b):
    if a == b:
        return "other"
    if a.lower() == b.lower():
        return "case_change"
    if len(a) == len(b):
        diffs = {(x, y) for x, y in zip(a, b) if x != y}
        if diffs and diffs <= O_ZERO:
            return "O_vs_0"
        if diffs and diffs <= L_ONE:
            return "l_vs_1"
    return "character_substitution"


def classify(clean_tokens, ocr_tokens):
    sm = difflib.SequenceMatcher(a=clean_tokens, b=ocr_tokens, autojunk=False)
    events = []

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue

        c = clean_tokens[i1:i2]
        o = ocr_tokens[j1:j2]
        clean_part = " ".join(c)
        ocr_part = " ".join(o)

        if tag == "replace" and len(c) == len(o):
            for a, b in zip(c, o):
                if a == b:
                    continue
                if a.lower() == b.lower():
                    kind = "case_change"
                elif len(a) == len(b):
                    kind = char_kind(a, b)
                elif a.replace("-", "").replace("/", "") == b.replace("-", "").replace("/", ""):
                    kind = "punctuation_change"
                elif a.translate(str.maketrans("", "", string.punctuation)).lower() == b.translate(str.maketrans("", "", string.punctuation)).lower():
                    kind = "punctuation_change"
                else:
                    kind = "character_substitution"
                events.append((kind, a, b))

        elif c and not o:
            events.append(("deleted_character", clean_part, ""))

        elif o and not c:
            events.append(("inserted_text", "", ocr_part))

        elif "".join(c).lower() == "".join(o).lower():
            if len(o) < len(c):
                events.append(("merged_words", clean_part, "".join(o)))
            else:
                events.append(("split_word", "".join(c), ocr_part))

        elif len(c) == 1 and len(o) == 1:
            a, b = c[0], o[0]
            if a.replace("-", "").replace("/", "") == b.replace("-", "").replace("/", ""):
                events.append(("punctuation_change", a, b))
            elif a.translate(str.maketrans("", "", string.punctuation)).lower() == b.translate(str.maketrans("", "", string.punctuation)).lower():
                events.append(("punctuation_change", a, b))
            else:
                events.append((char_kind(a, b), a, b))

        else:
            events.append(("other", clean_part, ocr_part))

    return events


def main():
    test = read_jsonl("data/processed/final_test.jsonl")
    ocr_rows = [
        r for r in read_jsonl("data/ocr/ocr_records.jsonl")
        if r.get("source") == "gold"
    ]
    ocr = {r["id"]: r for r in ocr_rows}

    totals = Counter()
    by_doctype = defaultdict(Counter)
    examples = defaultdict(list)
    missing = 0

    for row in test:
        rec = ocr.get(row["id"])
        if rec is None:
            missing += 1
            continue

        clean_tokens = row["text"].split()
        ocr_tokens = rec["ocr_text"].split()

        for kind, clean_part, ocr_part in classify(clean_tokens, ocr_tokens):
            totals[kind] += 1
            by_doctype[row["doc_type"]][kind] += 1
            if len(examples[kind]) < 5:
                examples[kind].append((clean_part, ocr_part))

    kinds = sorted(set(totals) | {
        "O_vs_0", "l_vs_1", "merged_words", "split_word",
        "case_change", "punctuation_change", "deleted_character",
        "inserted_text", "character_substitution", "other"
    })

    print(f"\nDocuments compared: {len(test) - missing} (missing OCR record: {missing})")
    print(f"{'Error type':<24}{'Count':>8}")
    for k in kinds:
        print(f"{k:<24}{totals[k]:>8}")
    print(f"{'total':<24}{sum(totals.values()):>8}")

    print("\nBy document type:")
    for dt in sorted(by_doctype):
        print(f"  {dt:<15}" + "  ".join(f"{k}={by_doctype[dt][k]}" for k in kinds if by_doctype[dt][k]))

    print("\nExamples (clean -> OCR):")
    for k in kinds:
        for clean_part, ocr_part in examples[k]:
            print(f"  [{k}] '{clean_part}' -> '{ocr_part}'")

    os.makedirs("reports", exist_ok=True)
    with open("reports/ocr_error_classes.json", "w", encoding="utf-8") as f:
        json.dump({
            "totals": dict(totals),
            "by_doc_type": {k: dict(v) for k, v in by_doctype.items()},
            "missing_ocr_records": missing
        }, f, indent=2, ensure_ascii=False)

    print("\nSaved -> reports/ocr_error_classes.json")


if __name__ == "__main__":
    main()
