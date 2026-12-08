import generator
from bio import to_bio, bio_to_spans

docs = generator.generate_batch(5, seed=11)
lines = []
for d in docs:
    o = to_bio(d)
    spans = bio_to_spans(d["text"], o["offsets"], o["tags"])
    text = d["text"]
    out = ""
    pos = 0
    for sp in spans:
        out += text[pos:sp["start"]] + "[" + sp["text"] + " | " + sp["label"] + "]"
        pos = sp["end"]
    out += text[pos:]
    lines.append(d["id"] + "\n" + out + "\n" + "-" * 60)

with open("reports/bio_check.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(len(docs), "documents -> reports/bio_check.txt")