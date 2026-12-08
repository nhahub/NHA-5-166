import sys

sys.path.insert(0, "src")
import generator


def test_invoices_are_valid():
    for _ in range(300):
        doc = generator.invoice()
        labels = {e["label"] for e in doc["core"]}
        assert {"ORG", "REF", "DATE", "PRODUCT"} <= labels
        assert doc["doc_type"] == "invoice"

def test_purchase_orders_are_valid():
    for _ in range(300):
        doc = generator.purchase_order()
        core_labels = {e["label"] for e in doc["core"]}
        extra_labels = {e["label"] for e in doc["extra"]}
        assert {"ORG", "REF", "DATE", "PRODUCT", "LOC"} <= core_labels
        assert {"BUYER", "SUPPLIER", "DELIVERY_ADDRESS", "DELIVERY_DATE", "TOTAL"} <= extra_labels
        assert doc["doc_type"] == "purchase_order"        

def test_multi_item_documents_use_different_products():
    expected = {"inv_e": 2, "inv_h": 3, "po_d": 2, "po_h": 3}
    seen = set()
    for _ in range(800):
        for doc in (generator.invoice(), generator.purchase_order()):
            if doc["template"] in expected:
                seen.add(doc["template"])
                products = [e["text"] for e in doc["core"] if e["label"] == "PRODUCT"]
                assert len(products) == expected[doc["template"]]
                assert len(set(products)) == len(products)
    assert seen == set(expected)


def test_invoice_template_split():
    train = {generator.invoice("train")["template"] for _ in range(500)}
    val = {generator.invoice("val")["template"] for _ in range(500)}
    assert train.isdisjoint(val)
    assert len(train) == 7
    assert len(val) == 3

def test_emails_are_valid():
    seen_core = set()
    seen_extra = set()
    for _ in range(400):
        doc = generator.email_doc()
        core_labels = {e["label"] for e in doc["core"]}
        extra_labels = {e["label"] for e in doc["extra"]}
        assert {"PER", "ORG", "DATE"} <= core_labels
        assert "SENDER" in extra_labels
        assert doc["doc_type"] == "email"
        seen_core |= core_labels
        seen_extra |= extra_labels
    assert {"REF", "LOC", "PRODUCT"} <= seen_core
    assert {"RECIPIENT", "EMAIL_ADDRESS", "PHONE", "SUBJECT"} <= seen_extra


def test_email_template_split():
    train = {generator.email_doc("train")["template"] for _ in range(500)}
    val = {generator.email_doc("val")["template"] for _ in range(500)}
    assert train.isdisjoint(val)
    assert len(train) == 7
    assert len(val) == 3

def test_cvs_are_valid():
    for _ in range(300):
        doc = generator.cv_doc()
        core_labels = {e["label"] for e in doc["core"]}
        extra_labels = {e["label"] for e in doc["extra"]}
        assert {"PER", "ORG", "DATE", "LOC"} <= core_labels
        assert {"EMAIL_ADDRESS", "PHONE", "JOB_TITLE", "DEGREE", "UNIVERSITY", "SKILL"} <= extra_labels
        assert not {"PRODUCT", "REF"} & core_labels
        assert doc["doc_type"] == "cv"

def test_batch_is_reproducible():
    a = generator.generate_batch(5, seed=1)
    b = generator.generate_batch(5, seed=1)
    assert [d["text"] for d in a] == [d["text"] for d in b]
    assert len(a) == 20

def test_po_template_split():
    train = {generator.purchase_order("train")["template"] for _ in range(500)}
    val = {generator.purchase_order("val")["template"] for _ in range(500)}
    assert train.isdisjoint(val)
    assert len(train) == 7
    assert len(val) == 3

def test_cv_template_split():
    train = {generator.cv_doc("train")["template"] for _ in range(500)}
    val = {generator.cv_doc("val")["template"] for _ in range(500)}
    assert train.isdisjoint(val)
    assert len(train) == 7
    assert len(val) == 3

def test_generate_batch_splits():
    tr = generator.generate_batch(60, seed=1, split="train")
    va = generator.generate_batch(60, seed=2, split="val")
    assert len(tr) == len(va) == 240
    assert {d["template"] for d in tr}.isdisjoint({d["template"] for d in va})
    assert {d["id"] for d in tr}.isdisjoint({d["id"] for d in va})