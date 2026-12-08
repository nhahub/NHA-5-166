import argparse
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pymupdf
from PIL import Image

from doc_classifier import predict_doc_type
from transformer_infer import extract_entities_trained
import zero_shot_extractor as zs

ZOOM = 2.0
CORE = {"PER", "ORG", "LOC", "DATE", "PRODUCT", "REF"}
MODES = ("trained", "zeroshot", "hybrid")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(
    r"(?<![\w/-])(?:\+\d{1,3}[\s-]?\(?\d{1,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}"
    r"|01[0125]\d{8}|01[0125][\s-]\d{4}[\s-]\d{4})(?![\w-])"
)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_state = {}


def build_text(items):
    parts = []
    words = []
    pos = 0
    prev = None
    for word, box, line_key in items:
        if prev is not None:
            parts.append(" " if line_key == prev else "\n")
            pos += 1
        parts.append(word)
        words.append({"text": word, "start": pos, "end": pos + len(word), "box": box})
        pos += len(word)
        prev = line_key
    return "".join(parts), words


def textract_items(png):
    import boto3
    from run_textract import get_region

    client = boto3.client("textract", region_name=get_region())
    resp = client.detect_document_text(Document={"Bytes": png})
    width, height = Image.open(io.BytesIO(png)).size
    blocks = {b["Id"]: b for b in resp["Blocks"]}
    items = []
    for block in resp["Blocks"]:
        if block["BlockType"] != "LINE":
            continue
        for rel in block.get("Relationships", []):
            if rel["Type"] != "CHILD":
                continue
            for child_id in rel["Ids"]:
                w = blocks[child_id]
                if w["BlockType"] != "WORD":
                    continue
                bb = w["Geometry"]["BoundingBox"]
                box = [
                    bb["Left"] * width,
                    bb["Top"] * height,
                    (bb["Left"] + bb["Width"]) * width,
                    (bb["Top"] + bb["Height"]) * height,
                ]
                items.append((w["Text"], box, block["Id"]))
    return items


def load_pdf(path):
    doc = pymupdf.open(path)
    page = doc[0]
    pix = page.get_pixmap(matrix=pymupdf.Matrix(ZOOM, ZOOM))
    png = pix.tobytes("png")
    raw = page.get_text("words")
    doc.close()
    if len(raw) >= 10:
        items = [
            (w[4], [w[0] * ZOOM, w[1] * ZOOM, w[2] * ZOOM, w[3] * ZOOM], (w[5], w[6]))
            for w in raw
        ]
        text, words = build_text(items)
        return text, words, png, "pdf_text_layer"
    text, words = build_text(textract_items(png))
    return text, words, png, "pdf_textract"


def load_image(path):
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, format="PNG")
    png = buf.getvalue()
    text, words = build_text(textract_items(png))
    return text, words, png, "image_textract"


def load_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in IMAGE_EXT:
        return load_image(path)
    with open(path, encoding="utf-8-sig") as f:
        return f.read(), [], None, "text"


def classify(text):
    out = predict_doc_type(text)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return str(out)


def gliner_entities(text, doc_type):
    if doc_type not in zs.WORDINGS:
        return []
    if "gliner" not in _state:
        from gliner import GLiNER

        _state["gliner"] = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
        _state["thresholds"] = zs.load_thresholds()
    kept, _ = zs.extract(_state["gliner"], text, doc_type, _state["thresholds"])
    return kept


def regex_entities(text):
    hits = []
    for label, pattern in (("EMAIL_ADDRESS", EMAIL), ("PHONE", PHONE)):
        for m in pattern.finditer(text):
            hits.append({
                "text": m.group(0),
                "label": label,
                "start": m.start(),
                "end": m.end(),
                "source": "regex",
            })
    return hits


def overlap(a, b):
    return a["start"] < b["end"] and b["start"] < a["end"]


def merge(text, base, zero_shot, regex):
    out = [dict(e, conflict=False) for e in base]

    for z in zero_shot:
        hit = [e for e in out if overlap(e, z)]
        if not hit:
            out.append(dict(z, conflict=False))
        elif z["label"] not in CORE:
            out = [e for e in out if e not in hit]
            out.append(dict(z, conflict=False))
        else:
            for e in hit:
                if e["label"] != z["label"]:
                    e["conflict"] = True

    for r in regex:
        out = [e for e in out if not (e["source"] == "zero_shot" and overlap(e, r))]
        if not any(overlap(e, r) for e in out):
            out.append(dict(r, conflict=False))

    out = [e for e in out if text[e["start"]:e["end"]] == e["text"]]
    out.sort(key=lambda e: (e["start"], e["end"]))
    return out


def process_document(path, return_layout=False, mode="hybrid"):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    text, words, png, kind = load_document(path)
    doc_type = classify(text)
    base = extract_entities_trained(text) if mode in ("trained", "hybrid") else []
    zero_shot = gliner_entities(text, doc_type) if mode in ("zeroshot", "hybrid") else []
    regex = regex_entities(text)
    entities = merge(text, base, zero_shot, regex)
    result = {
        "file": os.path.basename(path),
        "input": kind,
        "mode": mode,
        "doc_type": doc_type,
        "entities": [
            {
                "text": e["text"],
                "label": e["label"],
                "source": e["source"],
                "start": e["start"],
                "end": e["end"],
                "conflict": e["conflict"],
            }
            for e in entities
        ],
    }
    if return_layout:
        result["layout"] = {"text": text, "words": words, "image": png}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--out", default="")
    parser.add_argument("--mode", default="hybrid", choices=MODES)
    args = parser.parse_args()

    result = process_document(args.path, mode=args.mode)
    out_path = args.out
    if not out_path:
        os.makedirs("outputs/pipeline", exist_ok=True)
        name = os.path.splitext(os.path.basename(args.path))[0]
        out_path = os.path.join("outputs", "pipeline", name + ".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("saved:", out_path)


if __name__ == "__main__":
    main()
    