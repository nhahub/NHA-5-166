import sys
sys.path.insert(0, "src")
from hybrid_policy import extract_regex_candidates

cases = [
    ("Invoice No: INV-2026-0045",          "REF",  "INV-2026-0045"),
    ("Order ref ORD-48291 confirmed",      "REF",  "ORD-48291"),
    ("Issued on 15 March 2026 in Cairo",   "DATE", "15 March 2026"),
    ("Due date: March 15, 2026",           "DATE", "March 15, 2026"),
    ("PO#7731 dated 15/03/2026",           "REF",  "PO#7731"),
]

ok_count = 0
for text, label, expected in cases:
    got = [h["text"] for h in extract_regex_candidates(text) if h["label"] == label]
    ok = expected in got
    ok_count += ok
    print(("OK  " if ok else "FAIL"), label, "| expected:", expected, "| got:", got)
print(f"\n{ok_count}/{len(cases)} passed")