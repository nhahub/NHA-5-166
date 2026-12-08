import doc_classifier as c

rows = c.read_jsonl(c.GOLD_PATH)
labels = sorted({r["doc_type"] for r in rows})
matrix = {a: {b: 0 for b in labels} for a in labels}
wrong = []
for r in rows:
    pred, conf = c.predict_doc_type(r["text"])
    matrix[r["doc_type"]][pred] += 1
    if pred != r["doc_type"]:
        wrong.append((r["id"], r["doc_type"], pred, conf))

print("true \\ pred", labels)
for a in labels:
    print(a, [matrix[a][b] for b in labels])
print()
for w in wrong:
    print(w)