import sys

sys.path.insert(0, "src")
import generator
from bio import bio_to_spans, to_bio
from builder import DocBuilder


def test_known_example():
    b = DocBuilder()
    b.t("We received an order from ").e("Ahmed Mahmoud", core="PER").t(" of ").e("Vodafone", core="ORG")
    b.t(" in ").e("Cairo", core="LOC").t(" on ").e("15 March 2026", core="DATE").t(" for 10 ")
    b.e("Dell XPS 15", core="PRODUCT").t(" laptops, ref: ").e("ORD-48291", core="REF")
    doc = b.build()
    out = to_bio(doc)
    pairs = list(zip(out["tokens"], out["tags"]))
    assert ("Ahmed", "B-PER") in pairs
    assert ("Mahmoud", "I-PER") in pairs
    assert ("Vodafone", "B-ORG") in pairs
    assert out["bad"] == []
    spans = bio_to_spans(doc["text"], out["offsets"], out["tags"])
    assert [(s["text"], s["label"]) for s in spans] == [(e["text"], e["label"]) for e in doc["core"]]


def test_roundtrip_on_generated_docs():
    for d in generator.generate_batch(100, seed=7):
        out = to_bio(d)
        assert out["bad"] == [], (d["id"], out["bad"])
        spans = bio_to_spans(d["text"], out["offsets"], out["tags"])
        expected = sorted(d["core"], key=lambda e: e["start"])
        assert [(s["start"], s["end"], s["label"]) for s in spans] == [
            (e["start"], e["end"], e["label"]) for e in expected
        ]