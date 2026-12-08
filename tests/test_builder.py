import sys
import pytest

sys.path.insert(0, "src")
from builder import DocBuilder, verify


def test_offsets_match_text():
    b = DocBuilder()
    b.t("We received an order from ").e("Ahmed Mahmoud", core="PER")
    b.t(" of ").e("Vodafone", core="ORG")
    b.t(" in ").e("Cairo", core="LOC")
    b.t(", ref: ").e("ORD-48291", core="REF")
    doc = b.build()
    assert doc["text"] == "We received an order from Ahmed Mahmoud of Vodafone in Cairo, ref: ORD-48291"
    assert len(doc["core"]) == 4
    assert doc["core"][0]["start"] == 26
    assert doc["core"][0]["end"] == 39


def test_core_and_extra_on_same_span():
    b = DocBuilder()
    b.t("From: ").e("Sara Ali", core="PER", extra="SENDER")
    doc = b.build()
    assert doc["core"][0]["label"] == "PER"
    assert doc["extra"][0]["label"] == "SENDER"
    assert doc["core"][0]["start"] == doc["extra"][0]["start"]


def test_verify_catches_wrong_offset():
    doc = {
        "text": "Hello Cairo",
        "core": [{"start": 0, "end": 5, "label": "LOC", "text": "Cairo"}],
        "extra": [],
    }
    with pytest.raises(AssertionError):
        verify(doc)