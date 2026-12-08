import json
import os

import renderer

os.makedirs("data/images/pdf", exist_ok=True)
os.makedirs("data/images/scans", exist_ok=True)
layouts = list(renderer.LAYOUTS)

with open("data/synthetic/batch1.jsonl", encoding="utf-8") as f:
    docs = [json.loads(line) for line in f]

manifest = []
for i, d in enumerate(docs):
    layout = layouts[i % len(layouts)]
    pdf = f"data/images/pdf/{d['id']}.pdf"
    renderer.render_pdf(d, pdf, layout)
    entry = {"id": d["id"], "layout": layout, "pdf": pdf, "scan": None}
    if i < 100:
        png = f"data/images/scans/{d['id']}.png"
        renderer.pdf_to_png(pdf, png)
        scan = f"data/images/scans/{d['id']}_scan.jpg"
        renderer.degrade(png, scan, seed=i)
        os.remove(png)
        entry["scan"] = scan
    manifest.append(entry)

with open("data/images/manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=1)

print(len(manifest), "pdfs,", sum(1 for m in manifest if m["scan"]), "scans")