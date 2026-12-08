import os

import generator
import renderer

os.makedirs("data/images/samples", exist_ok=True)
docs = generator.generate_batch(2, seed=5)
layouts = list(renderer.LAYOUTS)
for i, d in enumerate(docs):
    base = f"data/images/samples/{d['id']}"
    renderer.render_pdf(d, base + ".pdf", layouts[i % len(layouts)])
    pages = renderer.pdf_to_png(base + ".pdf", base + ".png")
    renderer.degrade(base + ".png", base + "_scan.jpg", seed=i)
    print(d["id"], layouts[i % len(layouts)], pages, "page(s)")