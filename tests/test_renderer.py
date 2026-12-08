import os
import sys
import tempfile

import pdfplumber

sys.path.insert(0, "src")
import generator
import renderer


def squash(s):
    return "".join(s.split())


def test_pdf_keeps_all_entity_text():
    with tempfile.TemporaryDirectory() as tmp:
        for layout in renderer.LAYOUTS:
            for d in generator.generate_batch(5, seed=3):
                path = os.path.join(tmp, "doc.pdf")
                renderer.render_pdf(d, path, layout)
                with pdfplumber.open(path) as pdf:
                    extracted = squash("".join((p.extract_text() or "") for p in pdf.pages))
                for ent in d["core"] + d["extra"]:
                    assert squash(ent["text"]) in extracted, (d["id"], layout, ent)