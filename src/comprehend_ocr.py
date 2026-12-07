import hashlib
import json
import os

import boto3
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from gold import CORE_LABELS
from preprocessing import preprocess
from evaluate_ocr import gold_tags_on_ocr, core_only
from regex_rules import REF_PATTERN
from comprehend_baseline import COMPREHEND_MAP, split_tokens_into_chunks


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def project(tokens, s_idx, e_idx, entities, tags):
    positions = []
    pos = 0
    for i in range(s_idx, e_idx + 1):
        positions.append((i, pos, pos + len(tokens[i])))
        pos += len(tokens[i]) + 1
    for ent in entities:
        mapped = COMPREHEND_MAP.get(ent.get("Type"))
        if mapped not in CORE_LABELS:
            continue
        b, e = ent["BeginOffset"], ent["EndOffset"]
        hit = [i for i, cs, ce in positions if max(cs, b) < min(ce, e)]
        for k, i in enumerate(hit):
            if tags[i] == "O":
                tags[i] = ("B-" if k == 0 else "I-") + mapped


def main():
    test = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}
    preps = {r["id"]: preprocess(ocr[r["id"]]["ocr_text"]) for r in test}

    fp = hashlib.sha256(
        json.dumps([preps[r["id"]]["tokens"] for r in test], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    os.makedirs("reports/comprehend_cache", exist_ok=True)
    cache_path = f"reports/comprehend_cache/ocr_{fp}.json"

    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cached = json.load(f)
        print("Loaded Comprehend responses from local cache (no AWS calls).")
    else:
        comprehend = boto3.client("comprehend", region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
        cached = {}
        calls = chars = 0
        for r in test:
            tokens = preps[r["id"]]["tokens"]
            chunks = []
            for s, e, text in split_tokens_into_chunks(tokens):
                if not text.strip():
                    chunks.append({"start": s, "end": e, "entities": []})
                    continue
                resp = comprehend.detect_entities(Text=text, LanguageCode="en")
                calls += 1
                chars += len(text)
                chunks.append({"start": s, "end": e, "entities": resp.get("Entities", [])})
            cached[r["id"]] = chunks
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cached, f, ensure_ascii=False)
        print(f"Called Comprehend API: {calls} chunks, {chars} characters (cached locally)")

    y_true, y_pred = [], []
    for r in test:
        prep = preps[r["id"]]
        gold, _ = gold_tags_on_ocr(prep, ocr[r["id"]]["aligned_core"])
        tags = ["O"] * len(prep["tokens"])
        for ch in cached[r["id"]]:
            project(prep["tokens"], ch["start"], ch["end"], ch["entities"], tags)
        for i, tok in enumerate(prep["tokens"]):
            if REF_PATTERN.fullmatch(tok.strip()):
                tags[i] = "B-REF"
        y_true.append(core_only(gold))
        y_pred.append(core_only(tags))

    report = classification_report(
        y_true, y_pred, mode="strict", scheme=IOB2, output_dict=True, digits=4
    )

    print(f"\nComprehend on OCR text ({len(test)} test documents)")
    print(f"{'Label':<10}{'Precision':>11}{'Recall':>10}{'F1':>10}{'Support':>10}")
    for label in sorted(CORE_LABELS):
        r = report.get(label, {"precision": 0, "recall": 0, "f1-score": 0, "support": 0})
        print(f"{label:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}{int(r['support']):>10}")
    for name in ["micro avg", "macro avg"]:
        r = report[name]
        print(f"{name:<10}{r['precision']:>11.4f}{r['recall']:>10.4f}{r['f1-score']:>10.4f}")

    clean = None
    if os.path.exists("reports/baseline_comprehend_test.json"):
        with open("reports/baseline_comprehend_test.json", encoding="utf-8") as f:
            clean = json.load(f).get("overall", {}).get("f1")
    print(f"\nClean micro F1: {clean if clean is None else round(clean, 4)}")
    print(f"OCR micro F1:   {report['micro avg']['f1-score']:.4f}")

    with open("reports/comprehend_ocr_test.json", "w", encoding="utf-8") as f:
        json.dump({"per_label": report}, f, indent=2, default=lambda o: o.item())
    print("Saved -> reports/comprehend_ocr_test.json")


if __name__ == "__main__":
    main()