import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import process_document

OUT = "examples"
PDF = os.path.join("data", "images", "pdf")
SCANS = os.path.join("data", "images", "scans")
TYPES = ["invoice", "purchase_order", "email", "cv"]
IMG_EXT = (".jpg", ".jpeg", ".png")

FILES = []
for t in TYPES:
    FILES.append(os.path.join(PDF, f"{t}_00001.pdf"))
    FILES.append(os.path.join(PDF, f"{t}_00002.pdf"))
    scans = sorted(
        f for f in os.listdir(SCANS)
        if f.startswith(t + "_") and f.lower().endswith(IMG_EXT) and "_00000_" not in f
    )
    if scans:
        FILES.append(os.path.join(SCANS, scans[-1]))

os.makedirs(OUT, exist_ok=True)
for path in FILES:
    if not os.path.exists(path):
        print("skip (not found):", path)
        continue
    result = process_document(path, mode="hybrid")
    kind = "scan" if path.startswith(SCANS) else "pdf"
    name = os.path.splitext(os.path.basename(path))[0].replace("_scan", "")
    with open(os.path.join(OUT, f"{name}_{kind}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("saved:", name, kind, result["doc_type"], len(result["entities"]), "entities")