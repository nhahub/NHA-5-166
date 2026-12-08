import difflib
import json
import re

rows = [json.loads(line) for line in open("data/processed/final_test.jsonl", encoding="utf-8") if line.strip()]
ocr = {}
for line in open("data/ocr/ocr_records.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["source"] == "gold":
            ocr[r["id"]] = r


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


for row in rows:
    a = norm(row["text"])
    b = norm(ocr[row["id"]]["ocr_text"])
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            print(f"{row['id']} {row['doc_type']}: {a[max(0, i1-20):i1+20]!r} -> {b[max(0, j1-20):j2+20]!r}")