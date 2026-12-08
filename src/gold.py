import os
import re

from builder import verify

CORE_LABELS = {"PER", "ORG", "LOC", "DATE", "PRODUCT", "REF"}
EXTRA_LABELS = {
    "DUE_DATE", "QUANTITY", "UNIT_PRICE", "TAX", "TOTAL", "BUYER", "SUPPLIER",
    "DELIVERY_ADDRESS", "DELIVERY_DATE", "SENDER", "RECIPIENT", "SUBJECT",
    "EMAIL_ADDRESS", "PHONE", "JOB_TITLE", "DEGREE", "UNIVERSITY", "SKILL",
}
DOC_TYPES = ["invoice", "purchase_order", "email", "cv"]
OPENERS = {"[[": "core", "{{": "extra"}
CLOSE_RE = re.compile(r"::([A-Z_]+)(\]\]|\}\})")
HEADER_RE = re.compile(r"^@@\s+(\S+)(?:\s+(extras))?\s*$")


def parse_markup(marked):
    plain = []
    stack = []
    core = []
    extra = []
    i = 0
    while i < len(marked):
        two = marked[i:i + 2]
        if two in OPENERS:
            stack.append((OPENERS[two], len(plain)))
            i += 2
            continue
        m = CLOSE_RE.match(marked, i)
        if m and stack:
            kind, start = stack.pop()
            if (kind == "core") != (m.group(2) == "]]"):
                raise ValueError(f"mismatched brackets near: {marked[max(0, i - 30):i + 12]!r}")
            span = {"start": start, "end": len(plain), "label": m.group(1)}
            (core if kind == "core" else extra).append(span)
            i = m.end()
            continue
        plain.append(marked[i])
        i += 1
    if stack:
        raise ValueError("unclosed bracket")
    text = "".join(plain)
    for group in (core, extra):
        group.sort(key=lambda s: (s["start"], -s["end"]))
        for s in group:
            s["text"] = text[s["start"]:s["end"]]
    return text, core, extra


def split_documents(raw):
    docs = []
    cur = None
    for line in raw.splitlines():
        m = HEADER_RE.match(line)
        if m:
            cur = {"id": m.group(1), "extras": bool(m.group(2)), "lines": []}
            docs.append(cur)
        elif cur is not None:
            cur["lines"].append(line.rstrip())
        elif line.strip():
            raise ValueError("text found before the first @@ header")
    for d in docs:
        d["marked"] = "\n".join(d.pop("lines")).strip("\n")
    return docs


def check_gold_doc(doc):
    name = doc["id"]
    if doc["extra"] and not doc["has_extras"]:
        raise ValueError(f"{name}: extra labels used but the header has no 'extras'")
    for group, allowed in (("core", CORE_LABELS), ("extra", EXTRA_LABELS)):
        for e in doc[group]:
            if e["label"] not in allowed:
                raise ValueError(f"{name}: unknown {group} label {e['label']}")
            if not e["text"] or e["text"] != e["text"].strip():
                raise ValueError(f"{name}: empty span or edge whitespace: {e['text']!r}")
            if e["text"][-1] in ",.;:":
                raise ValueError(f"{name}: span ends with punctuation: {e['text']!r}")
    try:
        verify(doc)
    except AssertionError as ex:
        raise ValueError(f"{name}: {ex}")


def load_gold(directory="gold"):
    docs = []
    for doc_type in DOC_TYPES:
        path = os.path.join(directory, doc_type + ".txt")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            raw = f.read()
        for d in split_documents(raw):
            text, core, extra = parse_markup(d["marked"])
            doc = {
                "id": d["id"],
                "doc_type": doc_type,
                "template": "gold",
                "has_extras": d["extras"],
                "text": text,
                "core": core,
                "extra": extra,
            }
            check_gold_doc(doc)
            docs.append(doc)
    ids = [d["id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document ids")
    return docs