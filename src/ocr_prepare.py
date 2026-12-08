import json
import os
import random

import gold
import renderer


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pick_synthetic(path="data/synthetic/val.jsonl", per_type=25, seed=2026):
    rows = load_jsonl(path)
    rng = random.Random(seed)
    by_type = {}
    for r in rows:
        by_type.setdefault(r["doc_type"], []).append(r)
    chosen = []
    for doc_type in gold.DOC_TYPES:
        pool = list(by_type.get(doc_type, []))
        rng.shuffle(pool)
        chosen.extend(pool[:per_type])
    return chosen


def main():
    gold_docs = gold.load_gold("gold")
    syn_docs = pick_synthetic("data/synthetic/val.jsonl", per_type=25, seed=2026)
    docs = gold_docs + syn_docs

    os.makedirs("data/images/ocr_pdf", exist_ok=True)
    os.makedirs("data/images/ocr_png", exist_ok=True)
    os.makedirs("data/ocr", exist_ok=True)

    layouts = list(renderer.LAYOUTS)
    manifest = []
    for idx, doc in enumerate(docs):
        layout = layouts[idx % len(layouts)]
        doc_id = doc["id"]
        pdf_path = os.path.join("data/images/ocr_pdf", f"{doc_id}.pdf")
        png_path = os.path.join("data/images/ocr_png", f"{doc_id}.png")
        renderer.render_pdf(doc, pdf_path, layout)
        pages = renderer.pdf_to_png(pdf_path, png_path)
        manifest.append({
            "id": doc_id,
            "source": "gold" if doc.get("template") == "gold" else "synthetic",
            "doc_type": doc["doc_type"],
            "layout": layout,
            "pages": pages,
            "pdf_path": pdf_path,
            "png_path": png_path,
        })

    with open("data/ocr/ocr_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"prepared {len(manifest)} docs (gold={len(gold_docs)}, synthetic={len(syn_docs)})")
    multi = [m["id"] for m in manifest if m["pages"] > 1]
    print("multi-page:", len(multi), multi[:10])


if __name__ == "__main__":
    main()