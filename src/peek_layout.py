import sys
from pipeline import process_document

r = process_document(sys.argv[1], return_layout=True)
print("keys:", list(r.keys()))
print("entity example:", r["entities"][0] if r["entities"] else None)

lay = r["layout"]
print("layout keys:", list(lay.keys()))
print("word example:", lay["words"][0] if lay["words"] else None)
print("image:", type(lay["image"]), lay["image"] if isinstance(lay["image"], str) else "")