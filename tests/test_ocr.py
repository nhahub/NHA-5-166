import sys

sys.path.insert(0, "src")

from ocr import align_spans_to_ocr, extract_detect_words, extract_expense_fields


def test_extract_detect_words():
    resp = {
        "Blocks": [
            {
                "Id": "l1",
                "BlockType": "LINE",
                "Text": "Invoice INV-100",
                "Confidence": 99.5,
                "Geometry": {"BoundingBox": {"Left": 0.1, "Top": 0.2, "Width": 0.3, "Height": 0.05}},
            },
            {
                "Id": "w1",
                "BlockType": "WORD",
                "Text": "Invoice",
                "Confidence": 99.8,
                "Geometry": {"BoundingBox": {"Left": 0.1, "Top": 0.2, "Width": 0.1, "Height": 0.05}},
            },
        ]
    }
    res = extract_detect_words(resp)
    assert res["ocr_text"] == "Invoice INV-100"
    assert len(res["lines"]) == 1
    assert len(res["words"]) == 1
    assert res["words"][0]["box"] == [0.1, 0.2, 0.1, 0.05]


def test_extract_expense_fields():
    resp = {
        "ExpenseDocuments": [
            {
                "SummaryFields": [
                    {"Type": {"Text": "TOTAL"}, "ValueDetection": {"Text": "500 EGP", "Confidence": 98.1}}
                ],
                "LineItemGroups": [],
            }
        ]
    }
    fields = extract_expense_fields(resp)
    assert len(fields) == 1
    assert fields[0]["type"] == "TOTAL"
    assert fields[0]["text"] == "500 EGP"


def test_align_spans_exact_and_fuzzy():
    spans = [{"label": "LOC", "text": "Cairo"}, {"label": "ORG", "text": "Nile Soft"}]
    aligned = align_spans_to_ocr(spans, "Office in Cairo and Nile Soft team")
    assert aligned[0]["exact"] is True
    assert aligned[0]["score"] == 100.0
    assert aligned[1]["score"] >= 80.0