import sys

sys.path.insert(0, "src")

from baseline import evaluate_rows, extract_spans_from_tags, rule_predict_tags
from train_crf import word_features


def test_extract_spans_from_tags():
    tokens = ["ACME", "Corp", "in", "Cairo", "on", "2026-05-01"]
    tags = ["B-ORG", "I-ORG", "O", "B-LOC", "O", "B-DATE"]
    spans = extract_spans_from_tags(tokens, tags)
    assert spans == {("ORG", 0, 1), ("LOC", 3, 3), ("DATE", 5, 5)}


def test_rule_predict_and_evaluate():
    rows = [
        {
            "tokens": ["INV-101", "dated", "2026-01-10"],
            "tags": ["B-REF", "O", "B-DATE"],
        }
    ]
    preds = rule_predict_tags(rows[0]["tokens"])
    assert preds[0] == "B-REF"
    assert preds[2] == "B-DATE"
    res = evaluate_rows(rows, use_rules=True)
    assert res["f1"] == 1.0


def test_crf_word_features():
    feats = word_features(["Invoice", "INV-55"], ["NOUN", "PROPN"], 1)
    assert feats["w.lower()"] == "inv-55"
    assert feats["-1:pos"] == "NOUN"
    assert feats.get("EOS") is True