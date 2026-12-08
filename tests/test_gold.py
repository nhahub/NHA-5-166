import sys

import pytest

sys.path.insert(0, "src")
from gold import check_gold_doc, parse_markup, split_documents


def spans(items):
    return [(e["text"], e["label"]) for e in items]


def make(core, extra, has_extras):
    return {
        "id": "t_1",
        "doc_type": "email",
        "has_extras": has_extras,
        "text": "Ali Hassan lives in Cairo",
        "core": core,
        "extra": extra,
    }


def test_extra_wraps_core():
    text, core, extra = parse_markup("From: {{[[Ali Hassan::PER]]::SENDER}} in [[Cairo::LOC]]")
    assert text == "From: Ali Hassan in Cairo"
    assert spans(core) == [("Ali Hassan", "PER"), ("Cairo", "LOC")]
    assert spans(extra) == [("Ali Hassan", "SENDER")]


def test_extra_contains_core_and_plain_text():
    text, core, extra = parse_markup("Ship to {{12 Nasr Road, [[Suez::LOC]]::DELIVERY_ADDRESS}} today")
    assert text == "Ship to 12 Nasr Road, Suez today"
    assert spans(core) == [("Suez", "LOC")]
    assert spans(extra) == [("12 Nasr Road, Suez", "DELIVERY_ADDRESS")]
    assert extra[0]["start"] == 8


def test_unclosed_bracket_raises():
    with pytest.raises(ValueError):
        parse_markup("a [[Cairo b")


def test_mismatched_brackets_raise():
    with pytest.raises(ValueError):
        parse_markup("a [[Cairo::LOC}} b")


def test_split_documents():
    docs = split_documents("@@ a_1 extras\nline one\nline two\n\n@@ a_2\nother\n")
    assert [d["id"] for d in docs] == ["a_1", "a_2"]
    assert docs[0]["extras"] is True and docs[1]["extras"] is False
    assert docs[0]["marked"] == "line one\nline two"


def test_check_rejects_extras_when_not_flagged():
    doc = make([], [{"start": 0, "end": 10, "label": "SENDER", "text": "Ali Hassan"}], False)
    with pytest.raises(ValueError):
        check_gold_doc(doc)


def test_check_rejects_unknown_label():
    doc = make([{"start": 0, "end": 10, "label": "PERSON", "text": "Ali Hassan"}], [], False)
    with pytest.raises(ValueError):
        check_gold_doc(doc)


def test_check_rejects_padded_span():
    doc = make([{"start": 0, "end": 11, "label": "PER", "text": "Ali Hassan "}], [], False)
    with pytest.raises(ValueError):
        check_gold_doc(doc)