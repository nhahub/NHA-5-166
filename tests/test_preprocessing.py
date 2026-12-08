import sys

import pytest

sys.path.insert(0, "src")
import generator
from builder import DocBuilder
from preprocessing import clean, normalize_date, preprocess, preprocess_labeled


def test_html_and_entities():
    assert clean("<p>Hello&nbsp;<b>Ahmed</b> &amp; Sara</p>")[0] == "Hello Ahmed & Sara"


def test_email_in_angle_brackets_survives():
    assert clean("From: Ali <ali@x.com>")[0] == "From: Ali <ali@x.com>"
    assert clean("From: B <b.smith@x.com>")[0] == "From: B <b.smith@x.com>"


def test_quotes_and_dashes():
    assert clean("It\u2019s a \u201ctest\u201d \u2013 ok")[0] == 'It\'s a "test" - ok'


def test_space_collapse():
    assert clean("a   b  \n  c\n\n\n\nd")[0] == "a b\nc\n\nd"


def test_remap_entities():
    b = DocBuilder()
    b.t("Hello   ").e("Ahmed Mahmoud", core="PER").t("   of  ").e("Vodafone", core="ORG")
    out = preprocess_labeled(b.build())
    assert out["text"] == "Hello Ahmed Mahmoud of Vodafone"
    assert [(e["text"], e["label"]) for e in out["core"]] == [("Ahmed Mahmoud", "PER"), ("Vodafone", "ORG")]
    assert out["tags"] == ["O", "B-PER", "I-PER", "O", "B-ORG"]
    assert out["dropped"] == 0


def test_generated_docs_survive_preprocessing():
    for d in generator.generate_batch(25, seed=5):
        out = preprocess_labeled(d)
        assert out["dropped"] == 0
        assert out["bad"] == []
        assert len(out["tokens"]) == len(out["pos"]) == len(out["tags"]) == len(out["tag"])


@pytest.mark.parametrize("raw,iso", [
    ("15/03/2026", "2026-03-15"),
    ("March 15, 2026", "2026-03-15"),
    ("15th of March 2026", "2026-03-15"),
    ("2026-03-15", "2026-03-15"),
    ("Mar 15, 2026", "2026-03-15"),
    ("15-Mar-2026", "2026-03-15"),
    ("March 15th, 2026", "2026-03-15"),
    ("2019", "2019"),
    ("hello", None),
])
def test_normalize_date(raw, iso):
    assert normalize_date(raw) == iso


def test_pos_tags_present():
    out = preprocess("We received an order from Ahmed Mahmoud.")
    pairs = dict(zip(out["tokens"], out["pos"]))
    assert pairs["Ahmed"] == "PROPN"
    assert pairs["received"] == "VERB"