import json
import os
import re

from rapidfuzz import fuzz

import gold
import preprocessing


def extract_detect_words(raw_resp):
    words = []
    lines = []
    for block in raw_resp.get("Blocks", []):
        btype = block.get("BlockType")
        geom = block.get("Geometry", {}).get("BoundingBox", {})
        box = [
            round(geom.get("Left", 0.0), 4),
            round(geom.get("Top", 0.0), 4),
            round(geom.get("Width", 0.0), 4),
            round(geom.get("Height", 0.0), 4),
        ]
        if btype == "WORD":
            words.append({
                "id": block.get("Id"),
                "text": block.get("Text", ""),
                "box": box,
                "confidence": round(block.get("Confidence", 0.0), 2),
            })
        elif btype == "LINE":
            lines.append({
                "id": block.get("Id"),
                "text": block.get("Text", ""),
                "box": box,
                "confidence": round(block.get("Confidence", 0.0), 2),
            })
    ocr_text = "\n".join(line["text"] for line in lines)
    return {"ocr_text": ocr_text, "lines": lines, "words": words}


def extract_expense_fields(raw_resp):
    fields = []
    for doc in raw_resp.get("ExpenseDocuments", []):
        for f in doc.get("SummaryFields", []):
            ftype = f.get("Type", {}).get("Text", "")
            val = f.get("ValueDetection", {}).get("Text", "")
            if ftype and val:
                fields.append({
                    "scope": "summary",
                    "type": ftype,
                    "text": val,
                    "confidence": round(f.get("ValueDetection", {}).get("Confidence", 0.0), 2),
                })
        for grp in doc.get("LineItemGroups", []):
            for idx, item in enumerate(grp.get("LineItems", []), start=1):
                for f in item.get("LineItemExpenseFields", []):
                    ftype = f.get("Type", {}).get("Text", "")
                    val = f.get("ValueDetection", {}).get("Text", "")
                    if ftype and val:
                        fields.append({
                            "scope": f"line_{idx}",
                            "type": ftype,
                            "text": val,
                            "confidence": round(f.get("ValueDetection", {}).get("Confidence", 0.0), 2),
                        })
    return fields


def align_spans_to_ocr(spans, ocr_text):
    clean_ocr, _ = preprocessing.clean(ocr_text)
    ocr_tokens = [m.group(0) for m in re.finditer(r"\S+", clean_ocr)]
    aligned = []
    for sp in spans:
        target = sp["text"]
        pos = clean_ocr.find(target)
        if pos != -1:
            aligned.append({
                "label": sp["label"],
                "gold_text": target,
                "matched_text": target,
                "score": 100.0,
                "start": pos,
                "end": pos + len(target),
                "exact": True,
            })
            continue
        t_words = target.split()
        w_len = max(1, len(t_words))
        best_score = -1.0
        best_sub = ""
        for i in range(max(1, len(ocr_tokens) - w_len + 1)):
            cand = " ".join(ocr_tokens[i : i + w_len])
            sc = float(fuzz.ratio(target, cand))
            if sc > best_score:
                best_score = sc
                best_sub = cand
        pos2 = clean_ocr.find(best_sub) if best_sub else -1
        aligned.append({
            "label": sp["label"],
            "gold_text": target,
            "matched_text": best_sub,
            "score": round(best_score, 2),
            "start": pos2,
            "end": pos2 + len(best_sub) if pos2 != -1 else -1,
            "exact": False,
        })
    return aligned


def build_ocr_records(manifest_path="data/ocr/ocr_manifest.json", raw_dir="data/ocr/raw_detect", exp_dir="data/ocr/raw_expense"):
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    gold_by_id = {d["id"]: d for d in gold.load_gold("gold")}
    records = []
    for item in manifest:
        doc_id = item["id"]
        det_path = os.path.join(raw_dir, f"{doc_id}.json")
        if not os.path.exists(det_path):
            continue
        with open(det_path, encoding="utf-8") as f:
            raw_det = json.load(f)
        parsed = extract_detect_words(raw_det)
        exp_path = os.path.join(exp_dir, f"{doc_id}.json")
        expense_fields = []
        if os.path.exists(exp_path):
            with open(exp_path, encoding="utf-8") as f:
                expense_fields = extract_expense_fields(json.load(f))
        aligned_core = []
        aligned_extra = []
        if doc_id in gold_by_id:
            gdoc = gold_by_id[doc_id]
            aligned_core = align_spans_to_ocr(gdoc["core"], parsed["ocr_text"])
            aligned_extra = align_spans_to_ocr(gdoc["extra"], parsed["ocr_text"])
        records.append({
            "id": doc_id,
            "source": item["source"],
            "doc_type": item["doc_type"],
            "layout": item["layout"],
            "ocr_text": parsed["ocr_text"],
            "lines": parsed["lines"],
            "words": parsed["words"],
            "expense_fields": expense_fields,
            "aligned_core": aligned_core,
            "aligned_extra": aligned_extra,
        })
    return records


def main():
    records = build_ocr_records()
    out_path = "data/ocr/ocr_records.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    gold_recs = [r for r in records if r["source"] == "gold"]
    scores = [a["score"] for r in gold_recs for a in r["aligned_core"]]
    exact = sum(1 for a in [x for r in gold_recs for x in r["aligned_core"]] if a["exact"])
    exp_cnt = sum(1 for r in records if r["expense_fields"])
    print(f"ocr records: {len(records)} -> {out_path}")
    print(f"gold core spans aligned: {len(scores)} | exact: {exact}/{len(scores)} | mean score: {round(sum(scores)/max(1, len(scores)), 2)}")
    print(f"docs with expense fields: {exp_cnt}")


if __name__ == "__main__":
    main()