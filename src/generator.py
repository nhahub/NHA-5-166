import random
from datetime import timedelta

import formats
import lists
from builder import DocBuilder


def add_money(b, label=None, low=500, high=250000):
    parts = formats.money_parts(low, high)
    start = len(b.text)
    for text, is_currency in parts:
        if is_currency:
            b.e(text, extra="CURRENCY")
        else:
            b.t(text)
    end = len(b.text)
    if label:
        b.extra.append({"start": start, "end": end, "label": label, "text": b.text[start:end]})


def add_date(b, d, extra=None):
    b.e(formats.fmt_date(d), core="DATE", extra=extra)


def distinct_company(exclude):
    name = lists.company()
    while name == exclude:
        name = lists.company()
    return name

def distinct_product(exclude):
    name = lists.product()
    while name == exclude:
        name = lists.product()
    return name

def pick_templates(templates, val_names, split):
    if split == "train":
        return [t for t in templates if t.__name__ not in val_names]
    if split == "val":
        return [t for t in templates if t.__name__ in val_names]
    return templates

def inv_a(b, c):
    b.t("Invoice No: ").e(c["ref"], core="REF")
    b.t("\nDate: ")
    add_date(b, c["date"])
    b.t("\nFrom: ").e(c["vendor"], core="ORG").t(", ").e(c["city"], core="LOC")
    b.t("\nBill to: ").e(c["customer"], core="ORG")
    b.t("\nAttention: ").e(c["contact"], core="PER")
    b.t("\n\nItem: ").e(c["product"], core="PRODUCT")
    b.t("  Qty: ").e(str(c["qty"]), extra="QUANTITY")
    b.t("  Unit price: ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nTotal: ")
    add_money(b, "TOTAL")
    b.t("\nDue date: ")
    add_date(b, c["due"], "DUE_DATE")


def inv_b(b, c):
    b.t("Invoice ").e(c["ref"], core="REF").t(" was issued by ").e(c["vendor"], core="ORG")
    b.t(" on ")
    add_date(b, c["date"])
    b.t(" to ").e(c["customer"], core="ORG").t(" (").e(c["contact"], core="PER")
    b.t("), ").e(c["city"], core="LOC").t(". Charges: ")
    b.e(str(c["qty"]), extra="QUANTITY").t(" x ").e(c["product"], core="PRODUCT").t(" at ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t(" each, total ")
    add_money(b, "TOTAL")
    b.t(". Payment is due by ")
    add_date(b, c["due"], "DUE_DATE")
    b.t(".")


def inv_c(b, c):
    b.e(c["vendor"], core="ORG").t("\n").e(c["city"], core="LOC")
    b.t("\n\nTAX INVOICE\nInvoice #: ").e(c["ref"], core="REF")
    b.t("\nInvoice date: ")
    add_date(b, c["date"])
    b.t("\nPayment due: ")
    add_date(b, c["due"], "DUE_DATE")
    b.t("\n\nCustomer: ").e(c["customer"], core="ORG")
    b.t("\nContact: ").e(c["contact"], core="PER")
    b.t("\n\nDescription | Qty | Unit price\n").e(c["product"], core="PRODUCT").t(" | ")
    b.e(str(c["qty"]), extra="QUANTITY").t(" | ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\n\nTax: ")
    add_money(b, "TAX", 20, 20000)
    b.t("\nTotal due: ")
    add_money(b, "TOTAL")


def inv_d(b, c):
    b.t("Dear ").e(c["contact"], core="PER").t(",\n\nPlease find invoice ").e(c["ref"], core="REF")
    b.t(" dated ")
    add_date(b, c["date"])
    b.t(" for ").e(str(c["qty"]), extra="QUANTITY").t(" ").e(c["product"], core="PRODUCT")
    b.t(". The total amount of ")
    add_money(b, "TOTAL")
    b.t(" (including tax of ")
    add_money(b, "TAX", 20, 20000)
    b.t(") is payable to ").e(c["vendor"], core="ORG").t(" by ")
    add_date(b, c["due"], "DUE_DATE")
    b.t(".\n\nRegards,\n").e(c["vendor"], core="ORG").t(" Accounts, ").e(c["city"], core="LOC")


def inv_e(b, c):
    b.e(c["vendor"], core="ORG").t(" - Invoice\nRef: ").e(c["ref"], core="REF").t(" | Date: ")
    add_date(b, c["date"])
    b.t(" | Due: ")
    add_date(b, c["due"], "DUE_DATE")
    b.t("\nCustomer: ").e(c["customer"], core="ORG").t(", ").e(c["city"], core="LOC")
    b.t("\n1) ").e(c["product"], core="PRODUCT").t(" x").e(str(c["qty"]), extra="QUANTITY").t(" @ ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\n2) ").e(c["product2"], core="PRODUCT").t(" x").e(str(c["qty2"]), extra="QUANTITY").t(" @ ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nTax: ")
    add_money(b, "TAX", 20, 20000)
    b.t("\nGrand total: ")
    add_money(b, "TOTAL")


def inv_f(b, c):
    b.t("PROFORMA INVOICE\n\nInvoice Ref: ").e(c["ref"], core="REF")
    b.t("\nIssued: ")
    add_date(b, c["date"])
    b.t("\nTerms: payment due ")
    add_date(b, c["due"], "DUE_DATE")
    b.t("\n\nSupplier\n").e(c["vendor"], core="ORG").t("\n").e(c["city"], core="LOC")
    b.t("\n\nClient\n").e(c["customer"], core="ORG").t("\nFAO ").e(c["contact"], core="PER")
    b.t("\n\nGoods: ").e(c["product"], core="PRODUCT").t(" (")
    b.e(str(c["qty"]), extra="QUANTITY").t(" units at ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t(")\nVAT: ")
    add_money(b, "TAX", 20, 20000)
    b.t("\nAmount payable: ")
    add_money(b, "TOTAL")


def inv_g(b, c):
    b.t("Billing notice from ").e(c["vendor"], core="ORG").t(" (").e(c["city"], core="LOC").t(")\n\n")
    b.t("Dear ").e(c["customer"], core="ORG").t(" accounts team,\n\n")
    b.t("This is to notify you of invoice ").e(c["ref"], core="REF").t(" raised on ")
    add_date(b, c["date"])
    b.t(" for ").e(str(c["qty"]), extra="QUANTITY").t(" ").e(c["product"], core="PRODUCT")
    b.t(", requested by ").e(c["contact"], core="PER").t(". The invoice value is ")
    add_money(b, "TOTAL")
    b.t(" and settlement is expected before ")
    add_date(b, c["due"], "DUE_DATE")
    b.t(".")


def inv_h(b, c):
    b.t("INVOICE\n\nCustomer: ").e(c["customer"], core="ORG").t(", ").e(c["city"], core="LOC")
    b.t("\nContact: ").e(c["contact"], core="PER")
    b.t("\nInvoice no.: ").e(c["ref"], core="REF")
    b.t("\nDated: ")
    add_date(b, c["date"])
    b.t("\n\nLine items\n")
    items = [(c["product"], c["qty"]), (c["product2"], c["qty2"]), (c["product3"], c["qty3"])]
    for i, (p, q) in enumerate(items, 1):
        b.t(f"{i}. ").e(p, core="PRODUCT").t(" - qty ").e(str(q), extra="QUANTITY").t(" - ")
        add_money(b, "UNIT_PRICE", 50, 5000)
        b.t("\n")
    b.t("\nSubtotal tax: ")
    add_money(b, "TAX", 20, 20000)
    b.t("\nBalance due: ")
    add_money(b, "TOTAL")
    b.t("\nPay by: ")
    add_date(b, c["due"], "DUE_DATE")
    b.t("\nIssued by ").e(c["vendor"], core="ORG")


def inv_i(b, c):
    b.e(c["vendor"], core="ORG").t(" -> ").e(c["customer"], core="ORG").t("\n")
    b.t("Inv ").e(c["ref"], core="REF").t(" / ")
    add_date(b, c["date"])
    b.t("\n").e(str(c["qty"]), extra="QUANTITY").t(" x ").e(c["product"], core="PRODUCT")
    b.t(" delivered to ").e(c["contact"], core="PER").t(" in ").e(c["city"], core="LOC")
    b.t("\nTotal ")
    add_money(b, "TOTAL")
    b.t(" incl. ")
    add_money(b, "TAX", 20, 20000)
    b.t(" tax; due ")
    add_date(b, c["due"], "DUE_DATE")


def inv_j(b, c):
    b.t("Tax invoice ").e(c["ref"], core="REF").t("\n\nBill from:\n").e(c["vendor"], core="ORG")
    b.t("\nBill to:\n").e(c["customer"], core="ORG").t("\nShip to: ").e(c["city"], core="LOC")
    b.t("\n\nDate of issue: ")
    add_date(b, c["date"])
    b.t("\nDescription: ").e(c["product"], core="PRODUCT").t(", quantity ").e(str(c["qty"]), extra="QUANTITY")
    b.t("\nUnit price: ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nTotal amount: ")
    add_money(b, "TOTAL")
    b.t("\nPlease remit before ")
    add_date(b, c["due"], "DUE_DATE")
    b.t(" and send the remittance advice to ").e(c["contact"], core="PER")


INVOICE_TEMPLATES = [inv_a, inv_b, inv_c, inv_d, inv_e, inv_f, inv_g, inv_h, inv_i, inv_j]
INVOICE_VAL = ["inv_h", "inv_i", "inv_j"]


def invoice(split="all"):
    vendor = lists.company()
    date = formats.random_date()
    c = {
        "vendor": vendor,
        "customer": distinct_company(vendor),
        "contact": lists.person(),
        "city": lists.city(),
        "ref": formats.ref("invoice"),
        "date": date,
        "due": date + timedelta(days=random.choice([15, 30, 45, 60])),
        "product": lists.product(),
        "qty": formats.quantity(),
        "qty2": formats.quantity(),
        "qty3": formats.quantity(),
    }
    c["product2"] = distinct_product(c["product"])
    c["product3"] = distinct_product(c["product"])
    while c["product3"] == c["product2"]:
        c["product3"] = distinct_product(c["product"])
    template = random.choice(pick_templates(INVOICE_TEMPLATES, INVOICE_VAL, split))
    b = DocBuilder()
    template(b, c)
    add_footer(b, "invoice")
    doc = b.build()
    doc["doc_type"] = "invoice"
    doc["template"] = template.__name__
    return doc

STREETS = ["Tahrir Street", "Nasr Road", "El Gomhoria Street", "Salah Salem Road",
           "Industrial Zone 3", "Corniche Road", "Ramses Street", "Port Said Street"]

def add_address(b, c):
    start = len(b.text)
    b.t(f"{c['street_no']} {c['street']}, ")
    b.e(c["dcity"], core="LOC")
    b.extra.append({"start": start, "end": len(b.text), "label": "DELIVERY_ADDRESS", "text": b.text[start:]})


def po_a(b, c):
    b.t("PURCHASE ORDER\nPO Number: ").e(c["ref"], core="REF")
    b.t("\nOrder date: ")
    add_date(b, c["date"])
    b.t("\nBuyer: ").e(c["buyer"], core="ORG", extra="BUYER")
    b.t("\nSupplier: ").e(c["supplier"], core="ORG", extra="SUPPLIER")
    b.t("\nDeliver to: ")
    add_address(b, c)
    b.t("\nDelivery date: ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t("\n\nItem: ").e(c["product"], core="PRODUCT")
    b.t("  Qty: ").e(str(c["qty"]), extra="QUANTITY")
    b.t("  Unit price: ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nOrder total: ")
    add_money(b, "TOTAL")
    b.t("\nApproved by: ").e(c["contact"], core="PER")


def po_b(b, c):
    b.t("We received an order from ").e(c["contact"], core="PER").t(" of ")
    b.e(c["buyer"], core="ORG", extra="BUYER").t(" in ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date"])
    b.t(" for ").e(str(c["qty"]), extra="QUANTITY").t(" ").e(c["product"], core="PRODUCT")
    b.t(", ref: ").e(c["ref"], core="REF")
    b.t(". Supplier: ").e(c["supplier"], core="ORG", extra="SUPPLIER")
    b.t(". Delivery to ")
    add_address(b, c)
    b.t(" by ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t(". Order value: ")
    add_money(b, "TOTAL")
    b.t(".")


def po_c(b, c):
    b.t("Dear ").e(c["supplier_contact"], core="PER").t(",\n\nPlease find attached ").e(c["ref"], core="REF")
    b.t(" from ").e(c["buyer"], core="ORG", extra="BUYER").t(" for ")
    b.e(str(c["qty"]), extra="QUANTITY").t(" ").e(c["product"], core="PRODUCT")
    b.t(". Please confirm that ").e(c["supplier"], core="ORG", extra="SUPPLIER")
    b.t(" can deliver to ")
    add_address(b, c)
    b.t(" before ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t(". The agreed total is ")
    add_money(b, "TOTAL")
    b.t(".\n\nBest regards,\n").e(c["contact"], core="PER").t("\n").e(c["buyer"], core="ORG", extra="BUYER")


def po_d(b, c):
    b.e(c["buyer"], core="ORG", extra="BUYER").t(" - Purchase Order ").e(c["ref"], core="REF")
    b.t("\nDate: ")
    add_date(b, c["date"])
    b.t("\nTo: ").e(c["supplier"], core="ORG", extra="SUPPLIER").t(", ").e(c["scity"], core="LOC")
    b.t("\n1) ").e(c["product"], core="PRODUCT").t(" x").e(str(c["qty"]), extra="QUANTITY").t(" @ ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\n2) ").e(c["product2"], core="PRODUCT").t(" x").e(str(c["qty2"]), extra="QUANTITY").t(" @ ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nTotal: ")
    add_money(b, "TOTAL")
    b.t("\nDelivery address: ")
    add_address(b, c)
    b.t("\nExpected delivery: ")
    add_date(b, c["delivery"], "DELIVERY_DATE")


def po_e(b, c):
    b.t("Order ").e(c["ref"], core="REF").t(" | ").e(c["buyer"], core="ORG", extra="BUYER")
    b.t(" -> ").e(c["supplier"], core="ORG", extra="SUPPLIER").t(" | ")
    b.e(str(c["qty"]), extra="QUANTITY").t(" x ").e(c["product"], core="PRODUCT")
    b.t(" | total ")
    add_money(b, "TOTAL")
    b.t(" | deliver to ")
    add_address(b, c)
    b.t(" by ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t(" | contact: ").e(c["contact"], core="PER")


def po_f(b, c):
    b.e(c["buyer"], core="ORG", extra="BUYER").t(", ").e(c["city"], core="LOC")
    b.t("\nREQUEST FOR SUPPLY\n\nOrder reference: ").e(c["ref"], core="REF")
    b.t("\nDate of order: ")
    add_date(b, c["date"])
    b.t("\n\nTo: ").e(c["supplier"], core="ORG", extra="SUPPLIER")
    b.t("\nAttn: ").e(c["supplier_contact"], core="PER")
    b.t("\n\nWe request supply of ").e(str(c["qty"]), extra="QUANTITY").t(" units of ")
    b.e(c["product"], core="PRODUCT").t(". Delivery address: ")
    add_address(b, c)
    b.t(". Required by ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t(". Budget: ")
    add_money(b, "TOTAL")
    b.t(".\n\nOrdered by ").e(c["contact"], core="PER")


def po_g(b, c):
    b.t("Procurement notice\n").e(c["buyer"], core="ORG", extra="BUYER").t(" has placed order ")
    b.e(c["ref"], core="REF").t(" on ")
    add_date(b, c["date"])
    b.t(" with ").e(c["supplier"], core="ORG", extra="SUPPLIER").t(" for ")
    b.e(str(c["qty"]), extra="QUANTITY").t(" x ").e(c["product"], core="PRODUCT")
    b.t(". Unit price ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t(", total ")
    add_money(b, "TOTAL")
    b.t(". Goods to be delivered to ")
    add_address(b, c)
    b.t(" on or before ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t(". Contact person: ").e(c["contact"], core="PER").t(".")


def po_h(b, c):
    b.t("PO ").e(c["ref"], core="REF").t(" - ").e(c["buyer"], core="ORG", extra="BUYER")
    b.t("\nSupplier: ").e(c["supplier"], core="ORG", extra="SUPPLIER").t(" (").e(c["scity"], core="LOC").t(")")
    b.t("\nOrder date: ")
    add_date(b, c["date"])
    b.t("\n\nItems ordered\n")
    items = [(c["product"], c["qty"]), (c["product2"], c["qty2"]), (c["product3"], c["qty3"])]
    for i, (p, q) in enumerate(items, 1):
        b.t(f"{i}. ").e(p, core="PRODUCT").t(" | qty ").e(str(q), extra="QUANTITY").t(" | ")
        add_money(b, "UNIT_PRICE", 50, 5000)
        b.t("\n")
    b.t("\nOrder total: ")
    add_money(b, "TOTAL")
    b.t("\nShip to: ")
    add_address(b, c)
    b.t("\nDeliver by: ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t("\nBuyer contact: ").e(c["contact"], core="PER")


def po_i(b, c):
    b.e(c["buyer"], core="ORG", extra="BUYER").t(" orders ").e(str(c["qty"]), extra="QUANTITY").t(" ")
    b.e(c["product"], core="PRODUCT").t(" from ").e(c["supplier"], core="ORG", extra="SUPPLIER")
    b.t(" (order ").e(c["ref"], core="REF").t(", ")
    add_date(b, c["date"])
    b.t("). Ship to ")
    add_address(b, c)
    b.t(" by ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t("; total ")
    add_money(b, "TOTAL")
    b.t("; contact ").e(c["contact"], core="PER").t(".")


def po_j(b, c):
    b.t("Purchase Order No. ").e(c["ref"], core="REF").t("\n\nIssued to: ")
    b.e(c["supplier"], core="ORG", extra="SUPPLIER").t("\nIssued by: ")
    b.e(c["buyer"], core="ORG", extra="BUYER").t(", ").e(c["city"], core="LOC")
    b.t("\nPO date: ")
    add_date(b, c["date"])
    b.t("\nDelivery location: ")
    add_address(b, c)
    b.t("\nDelivery required: ")
    add_date(b, c["delivery"], "DELIVERY_DATE")
    b.t("\n\nDescription: ").e(c["product"], core="PRODUCT")
    b.t("\nQuantity: ").e(str(c["qty"]), extra="QUANTITY")
    b.t("\nUnit price: ")
    add_money(b, "UNIT_PRICE", 50, 5000)
    b.t("\nTotal value: ")
    add_money(b, "TOTAL")
    b.t("\n\nAuthorized by: ").e(c["contact"], core="PER")
    b.t("\nSupplier representative: ").e(c["supplier_contact"], core="PER")


PO_TEMPLATES = [po_a, po_b, po_c, po_d, po_e, po_f, po_g, po_h, po_i, po_j]
PO_VAL = ["po_h", "po_i", "po_j"]


def purchase_order(split="all"):
    buyer = lists.company()
    date = formats.random_date()
    c = {
        "buyer": buyer,
        "supplier": distinct_company(buyer),
        "contact": lists.person(),
        "supplier_contact": lists.person(),
        "city": lists.city(),
        "scity": lists.city(),
        "dcity": lists.city(),
        "street_no": random.randint(1, 250),
        "street": random.choice(STREETS),
        "ref": formats.ref("po"),
        "date": date,
        "delivery": date + timedelta(days=random.choice([7, 14, 21, 30])),
        "product": lists.product(),
        "qty": formats.quantity(),
        "qty2": formats.quantity(),
        "qty3": formats.quantity(),
    }
    c["product2"] = distinct_product(c["product"])
    c["product3"] = distinct_product(c["product"])
    while c["product3"] == c["product2"]:
        c["product3"] = distinct_product(c["product"])
    template = random.choice(pick_templates(PO_TEMPLATES, PO_VAL, split))
    b = DocBuilder()
    template(b, c)
    add_footer(b, "purchase_order")
    doc = b.build()
    doc["doc_type"] = "purchase_order"
    doc["template"] = template.__name__
    return doc

def add_sender(b, c):
    b.e(c["sender"], core="PER", extra="SENDER")


def add_recipient(b, c):
    b.e(c["recipient"], core="PER", extra="RECIPIENT")


def add_email(b, address):
    b.e(address, extra="EMAIL_ADDRESS")


def add_phone(b, c):
    b.e(c["phone"], extra="PHONE")


def add_subject(b, c):
    start = len(b.text)
    kind = random.randint(0, 3)
    if kind == 0:
        b.t("Order ").e(c["ref"], core="REF").t(" delivery update")
    elif kind == 1:
        b.t("Re: invoice ").e(c["ref"], core="REF").t(" payment")
    elif kind == 2:
        b.t("Quotation request for ").e(c["product"], core="PRODUCT")
    else:
        b.t("Follow-up on ").e(c["ref"], core="REF")
    b.extra.append({"start": start, "end": len(b.text), "label": "SUBJECT", "text": b.text[start:]})


def em_a(b, c):
    b.t("From: ")
    add_sender(b, c)
    b.t(" <")
    add_email(b, c["email_s"])
    b.t(">\nTo: ")
    add_recipient(b, c)
    b.t(" <")
    add_email(b, c["email_r"])
    b.t(">\nDate: ")
    add_date(b, c["date"])
    b.t("\nSubject: ")
    add_subject(b, c)
    b.t(f"\n\nDear {c['title']} ").e(c["recipient"], core="PER")
    b.t(",\n\nThank you for your message. We confirm that ").e(c["product"], core="PRODUCT")
    b.t(" for ").e(c["org_r"], core="ORG").t(" will be dispatched from ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date2"])
    b.t(". Our reference is ").e(c["ref"], core="REF").t(". For any questions call me on ")
    add_phone(b, c)
    b.t(".\n\nBest regards,\n")
    add_sender(b, c)
    b.t("\n").e(c["org_s"], core="ORG")


def em_b(b, c):
    b.e(c["org_s"], core="ORG").t("\n").e(c["city"], core="LOC").t("\n")
    add_date(b, c["date"])
    b.t(f"\n\n{c['title']} ")
    add_recipient(b, c)
    b.t("\n").e(c["org_r"], core="ORG").t("\n\nSubject: ")
    add_subject(b, c)
    b.t(f"\n\nDear {c['title']} ").e(c["recipient"], core="PER")
    b.t(",\n\nWe write regarding reference ").e(c["ref"], core="REF")
    b.t(". Your order of ").e(c["product"], core="PRODUCT").t(" has been processed and delivery is scheduled for ")
    add_date(b, c["date2"])
    b.t(". Please contact ")
    add_sender(b, c)
    b.t(" on ")
    add_phone(b, c)
    b.t(" or at ")
    add_email(b, c["email_s"])
    b.t(".\n\nYours sincerely,\n").e(c["sender"], core="PER").t("\n").e(c["org_s"], core="ORG")


def em_c(b, c):
    b.t("Hi ")
    add_recipient(b, c)
    b.t(",\n\nQuick update on ").e(c["ref"], core="REF").t(" from ").e(c["org_s"], core="ORG")
    b.t(": the ").e(c["product"], core="PRODUCT").t(" is ready in ").e(c["city"], core="LOC")
    b.t(" and can ship by ")
    add_date(b, c["date2"])
    b.t(". Call me on ")
    add_phone(b, c)
    b.t(" or write to ")
    add_email(b, c["email_s"])
    b.t(".\n\nThanks,\n")
    add_sender(b, c)


def em_d(b, c):
    b.t("Subject: ")
    add_subject(b, c)
    b.t("\n\nHi ")
    add_recipient(b, c)
    b.t(",\n\nThanks for the update. ").e(c["org_r"], core="ORG").t(" has approved ").e(c["ref"], core="REF")
    b.t(" and the ").e(c["product"], core="PRODUCT").t(" delivery to ").e(c["city"], core="LOC").t(" on ")
    add_date(b, c["date2"])
    b.t(".\n\nRegards,\n")
    add_sender(b, c)
    b.t("\n")
    add_phone(b, c)
    b.t("\n\nOn ")
    add_date(b, c["date"])
    b.t(", ").e(c["recipient"], core="PER").t(" <")
    add_email(b, c["email_r"])
    b.t("> wrote:\n> Please confirm the order.")


def em_e(b, c):
    b.t("From: ")
    add_sender(b, c)
    b.t(" <")
    add_email(b, c["email_s"])
    b.t(">\nSubject: ")
    add_subject(b, c)
    b.t(f"\n\nDear {c['title']} ")
    b.e(c["recipient"], core="PER", extra="RECIPIENT")
    b.t(",\n\nI would like to meet at ").e(c["org_r"], core="ORG").t("'s office in ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date2"])
    b.t(" to discuss ").e(c["ref"], core="REF").t(". Please reply to ")
    add_email(b, c["email_s"])
    b.t(" or call ")
    add_phone(b, c)
    b.t(".\n\nKind regards,\n").e(c["sender"], core="PER").t(", ").e(c["org_s"], core="ORG")


def em_f(b, c):
    b.t("To: ")
    add_recipient(b, c)
    b.t(", ").e(c["org_r"], core="ORG")
    b.t("\nFrom: ")
    add_sender(b, c)
    b.t(", ").e(c["org_s"], core="ORG")
    b.t("\nDate: ")
    add_date(b, c["date"])
    b.t("\nRe: ")
    add_subject(b, c)
    b.t(f"\n\nDear {c['title']} ").e(c["recipient"], core="PER")
    b.t(",\n\nFurther to our discussion, we confirm shipment of ").e(c["product"], core="PRODUCT")
    b.t(" to ").e(c["city"], core="LOC").t(". Please reference ").e(c["ref"], core="REF")
    b.t(" in all correspondence.\n\nSincerely,\n")
    add_sender(b, c)
    b.t("\n")
    add_email(b, c["email_s"])


def em_g(b, c):
    b.t("Hello ")
    add_recipient(b, c)
    b.t(",\n\nReminder about ").e(c["ref"], core="REF").t(". The ").e(c["product"], core="PRODUCT")
    b.t(" order from ").e(c["org_r"], core="ORG").t(" is still pending. Could you confirm by ")
    add_date(b, c["date2"])
    b.t("?\n\nThanks,\n")
    add_sender(b, c)
    b.t(" | ").e(c["org_s"], core="ORG").t(" | ")
    add_phone(b, c)


def em_h(b, c):
    b.t("Subject: ")
    add_subject(b, c)
    b.t("\nFrom: ")
    add_sender(b, c)
    b.t("\nTo: ")
    add_recipient(b, c)
    b.t("\n\nHello ").e(c["recipient"], core="PER")
    b.t(",\n\nYou are invited to a meeting at ").e(c["org_s"], core="ORG").t(" in ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date2"])
    b.t(" to review ").e(c["ref"], core="REF").t(" and the ").e(c["product"], core="PRODUCT")
    b.t(" delivery plan.\n\nBest,\n")
    add_sender(b, c)
    b.t("\nDirect line: ")
    add_phone(b, c)
    b.t("\nEmail: ")
    add_email(b, c["email_s"])


def em_i(b, c):
    b.t("Dear ").e(c["org_r"], core="ORG").t(" team,\n\nYour order ").e(c["ref"], core="REF")
    b.t(" containing ").e(c["product"], core="PRODUCT").t(" left our warehouse in ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date"])
    b.t(" and is expected to arrive on ")
    add_date(b, c["date2"])
    b.t(". Questions? Reach ")
    add_sender(b, c)
    b.t(" at ")
    add_email(b, c["email_s"])
    b.t(" or ")
    add_phone(b, c)
    b.t(".\n\nRegards,\n").e(c["org_s"], core="ORG").t(" Customer Service")


def em_j(b, c):
    b.t("From: ")
    add_sender(b, c)
    b.t(" (").e(c["org_s"], core="ORG").t(")\nTo: ")
    add_recipient(b, c)
    b.t(" (").e(c["org_r"], core="ORG").t(")\nSent: ")
    add_date(b, c["date"])
    b.t("\n\nHi ").e(c["recipient"], core="PER")
    b.t(",\n\nThank you for your payment regarding ").e(c["ref"], core="REF")
    b.t(". We have scheduled the ").e(c["product"], core="PRODUCT").t(" for dispatch to ").e(c["city"], core="LOC")
    b.t(" on ")
    add_date(b, c["date2"])
    b.t(".\n\nWarm regards,\n")
    add_sender(b, c)
    b.t("\nMobile: ")
    add_phone(b, c)


EMAIL_TEMPLATES = [em_a, em_b, em_c, em_d, em_e, em_f, em_g, em_h, em_i, em_j]
EMAIL_VAL = ["em_h", "em_i", "em_j"]


def email_doc(split="all"):
    sender = lists.person()
    recipient = lists.person()
    while recipient == sender:
        recipient = lists.person()
    org_s = lists.company()
    org_r = distinct_company(org_s)
    date = formats.random_date()
    c = {
        "sender": sender,
        "recipient": recipient,
        "org_s": org_s,
        "org_r": org_r,
        "city": lists.city(),
        "ref": formats.ref("email"),
        "date": date,
        "date2": date + timedelta(days=random.choice([3, 7, 10, 14])),
        "product": lists.product(),
        "phone": formats.phone(),
        "email_s": formats.email(sender, org_s),
        "email_r": formats.email(recipient, org_r),
        "title": random.choice(["Dr.", "Eng."]),
    }
    template = random.choice(pick_templates(EMAIL_TEMPLATES, EMAIL_VAL, split))
    b = DocBuilder()
    template(b, c)
    add_footer(b, "email")
    doc = b.build()
    doc["doc_type"] = "email"
    doc["template"] = template.__name__
    return doc

def add_years(b, start, end):
    b.e(str(start), core="DATE").t(" - ")
    if end is None:
        b.t("Present")
    else:
        b.e(str(end), core="DATE")


def add_period(b, start, end):
    b.e(str(start), core="DATE").t(" to ")
    if end is None:
        b.t("Present")
    else:
        b.e(str(end), core="DATE")


def add_skills(b, skills, sep=", "):
    for i, s in enumerate(skills):
        if i:
            b.t(sep)
        b.e(s, extra="SKILL")


def cv_a(b, c):
    b.e(c["name"], core="PER").t("\n")
    b.e(c["jobs"][0]["title"], extra="JOB_TITLE").t("\n")
    b.e(c["city"], core="LOC").t(" | ")
    add_phone(b, c)
    b.t(" | ")
    add_email(b, c["email"])
    b.t("\n\nEXPERIENCE\n")
    for j in c["jobs"]:
        b.e(j["title"], extra="JOB_TITLE").t(", ").e(j["org"], core="ORG").t(" (")
        add_years(b, j["start"], j["end"])
        b.t(")\n")
    b.t("\nEDUCATION\n")
    for e in c["edu"]:
        b.e(e["degree"], extra="DEGREE").t(", ").e(e["univ"], core="ORG", extra="UNIVERSITY").t(" (")
        add_years(b, e["start"], e["end"])
        b.t(")\n")
    b.t("\nSKILLS\n")
    add_skills(b, c["skills"])


def cv_b(b, c):
    j = c["jobs"][0]
    b.e(c["name"], core="PER").t(" is a ").e(j["title"], extra="JOB_TITLE").t(" based in ")
    b.e(c["city"], core="LOC").t(". From ")
    add_period(b, j["start"], j["end"])
    b.t(" they worked at ").e(j["org"], core="ORG")
    if len(c["jobs"]) > 1:
        k = c["jobs"][1]
        b.t(", and before that as a ").e(k["title"], extra="JOB_TITLE").t(" at ").e(k["org"], core="ORG")
        b.t(" (")
        add_period(b, k["start"], k["end"])
        b.t(")")
    e = c["edu"][0]
    b.t(". Holds a ").e(e["degree"], extra="DEGREE").t(" from ")
    b.e(e["univ"], core="ORG", extra="UNIVERSITY").t(" (class of ").e(str(e["end"]), core="DATE")
    b.t("). Skills include ")
    add_skills(b, c["skills"])
    b.t(". Contact: ")
    add_email(b, c["email"])
    b.t(" or ")
    add_phone(b, c)
    b.t(".")


def cv_c(b, c):
    b.t("CURRICULUM VITAE\nName: ").e(c["name"], core="PER")
    b.t("\nLocation: ").e(c["city"], core="LOC")
    b.t("\nEmail: ")
    add_email(b, c["email"])
    b.t("\nPhone: ")
    add_phone(b, c)
    b.t("\nCurrent role: ").e(c["jobs"][0]["title"], extra="JOB_TITLE").t(" at ").e(c["jobs"][0]["org"], core="ORG")
    e = c["edu"][0]
    b.t("\nEducation: ").e(e["degree"], extra="DEGREE").t(", ").e(e["univ"], core="ORG", extra="UNIVERSITY")
    b.t(", ").e(str(e["end"]), core="DATE")
    b.t("\nSkills: ")
    add_skills(b, c["skills"], " | ")


def cv_d(b, c):
    b.e(c["name"], core="PER").t("\n")
    add_email(b, c["email"])
    b.t("  ")
    add_phone(b, c)
    b.t("\n\nWork history\n")
    for j in c["jobs"]:
        add_years(b, j["start"], j["end"])
        b.t("  ").e(j["org"], core="ORG").t(", ").e(lists.city(), core="LOC")
        b.t("\n   ").e(j["title"], extra="JOB_TITLE").t("\n")
    e = c["edu"][0]
    b.t("\nEducation\n").e(e["degree"], extra="DEGREE").t(" - ").e(e["univ"], core="ORG", extra="UNIVERSITY")
    b.t("\n\nCore skills: ")
    add_skills(b, c["skills"], "; ")


def cv_e(b, c):
    b.t("Profile\n").e(c["name"], core="PER").t(" | ").e(c["city"], core="LOC").t(" | ")
    add_email(b, c["email"])
    b.t("\n\nEducation\n")
    for e in c["edu"]:
        b.e(e["univ"], core="ORG", extra="UNIVERSITY").t(" - ").e(e["degree"], extra="DEGREE").t(", ")
        add_years(b, e["start"], e["end"])
        b.t("\n")
    b.t("\nProfessional experience\n")
    for j in c["jobs"]:
        b.e(j["title"], extra="JOB_TITLE").t(" at ").e(j["org"], core="ORG").t(", ")
        add_years(b, j["start"], j["end"])
        b.t("\n")
    b.t("\nTechnical skills: ")
    add_skills(b, c["skills"])
    b.t("\nPhone: ")
    add_phone(b, c)


def cv_f(b, c):
    j = c["jobs"][0]
    e = c["edu"][0]
    b.t("PERSONAL STATEMENT\n")
    b.e(c["name"], core="PER").t(" - ").e(j["title"], extra="JOB_TITLE").t(" - ").e(c["city"], core="LOC")
    b.t("\n\nI am a motivated professional. My most recent role was at ").e(j["org"], core="ORG")
    b.t(". I graduated with a ").e(e["degree"], extra="DEGREE").t(" from ")
    b.e(e["univ"], core="ORG", extra="UNIVERSITY").t(" in ").e(str(e["end"]), core="DATE")
    b.t(".\n\nKey skills: ")
    add_skills(b, c["skills"])
    b.t("\nContact: ")
    add_email(b, c["email"])
    b.t(" | ")
    add_phone(b, c)


def cv_g(b, c):
    b.e(c["name"], core="PER").t("\n").e(c["city"], core="LOC").t("\n")
    add_email(b, c["email"])
    b.t("\n")
    add_phone(b, c)
    b.t("\n\nCAREER HISTORY\n")
    for j in c["jobs"]:
        b.t("- ").e(j["title"], extra="JOB_TITLE").t(" @ ").e(j["org"], core="ORG").t(", ")
        add_period(b, j["start"], j["end"])
        b.t("\n")
    b.t("\nQUALIFICATIONS\n")
    for e in c["edu"]:
        b.t("- ").e(e["degree"], extra="DEGREE").t(" (").e(e["univ"], core="ORG", extra="UNIVERSITY")
        b.t(", ").e(str(e["end"]), core="DATE").t(")\n")
    b.t("\nSKILLS\n")
    add_skills(b, c["skills"], " / ")


def cv_h(b, c):
    j = c["jobs"][0]
    b.t("RESUME\n\nName: ").e(c["name"], core="PER")
    b.t("\nAddress: ").e(c["city"], core="LOC")
    b.t("\nTel: ")
    add_phone(b, c)
    b.t("\nE-mail: ")
    add_email(b, c["email"])
    b.t("\n\nObjective: to continue my career as a ").e(j["title"], extra="JOB_TITLE")
    b.t(" in a leading company.\n\nWork experience\n")
    for k in c["jobs"]:
        b.e(k["org"], core="ORG").t(" - ").e(k["title"], extra="JOB_TITLE").t(" - ")
        add_years(b, k["start"], k["end"])
        b.t("\n")
    b.t("\nEducation: ")
    for i, e in enumerate(c["edu"]):
        if i:
            b.t("; ")
        b.e(e["degree"], extra="DEGREE").t(", ").e(e["univ"], core="ORG", extra="UNIVERSITY").t(" ")
        b.e(str(e["end"]), core="DATE")
    b.t("\nSkills: ")
    add_skills(b, c["skills"])


def cv_i(b, c):
    e = c["edu"][0]
    b.e(c["name"], core="PER").t(" | ").e(c["jobs"][0]["title"], extra="JOB_TITLE").t(" | ").e(c["city"], core="LOC")
    b.t("\n")
    add_email(b, c["email"])
    b.t(" | ")
    add_phone(b, c)
    b.t("\n\nEducation: ").e(e["univ"], core="ORG", extra="UNIVERSITY").t(", ").e(e["degree"], extra="DEGREE")
    b.t(", graduated ").e(str(e["end"]), core="DATE")
    b.t("\nExperience: ")
    for i, j in enumerate(c["jobs"]):
        if i:
            b.t("; ")
        b.e(j["org"], core="ORG").t(" as ").e(j["title"], extra="JOB_TITLE").t(" (")
        add_years(b, j["start"], j["end"])
        b.t(")")
    b.t("\nTools and skills: ")
    add_skills(b, c["skills"], ", ")


def cv_j(b, c):
    b.t("CURRICULUM VITAE OF ").e(c["name"], core="PER")
    b.t("\n\nContact details\n")
    add_email(b, c["email"])
    b.t("\n")
    add_phone(b, c)
    b.t("\n").e(c["city"], core="LOC")
    b.t("\n\nExperience\n")
    for j in c["jobs"]:
        add_years(b, j["start"], j["end"])
        b.t(": ").e(j["title"], extra="JOB_TITLE").t(" at ").e(j["org"], core="ORG").t("\n")
    b.t("\nStudies\n")
    for e in c["edu"]:
        add_years(b, e["start"], e["end"])
        b.t(": ").e(e["degree"], extra="DEGREE").t(" at ").e(e["univ"], core="ORG", extra="UNIVERSITY").t("\n")
    b.t("\nSkill set: ")
    add_skills(b, c["skills"], "; ")


CV_TEMPLATES = [cv_a, cv_b, cv_c, cv_d, cv_e, cv_f, cv_g, cv_h, cv_i, cv_j]
CV_VAL = ["cv_h", "cv_i", "cv_j"]


def cv_doc(split="all"):
    name = lists.person()
    edu_start = random.randint(2005, 2016)
    edu_end = edu_start + random.choice([4, 5])
    edu = [{"degree": lists.degree(), "univ": lists.university(), "start": edu_start, "end": edu_end}]
    if random.random() < 0.3:
        edu.append({"degree": lists.degree(), "univ": lists.university(), "start": edu_end, "end": edu_end + 2})
    t = edu[-1]["end"]
    jobs = []
    used = set()
    for _ in range(random.choice([1, 2, 3])):
        if t >= 2026:
            break
        org = lists.company()
        while org in used:
            org = lists.company()
        used.add(org)
        end = min(t + random.randint(1, 4), 2026)
        jobs.append({"title": lists.job_title(), "org": org, "start": t, "end": end})
        t = end
    if random.random() < 0.6:
        jobs[-1]["end"] = None
    jobs.reverse()
    c = {
        "name": name,
        "city": lists.city(),
        "phone": formats.phone(),
        "email": formats.email(name, jobs[0]["org"]),
        "edu": edu,
        "jobs": jobs,
        "skills": random.sample(lists.SKILLS, random.randint(3, 6)),
    }
    template = random.choice(pick_templates(CV_TEMPLATES, CV_VAL, split))
    b = DocBuilder()
    template(b, c)
    add_footer(b, "cv")
    doc = b.build()
    doc["doc_type"] = "cv"
    doc["template"] = template.__name__
    return doc

GENERATORS = {
    "invoice": invoice,
    "purchase_order": purchase_order,
    "email": email_doc,
    "cv": cv_doc,
}


def generate_batch(n_per_type, seed=None, split="all"):
    if seed is not None:
        random.seed(seed)
        lists.fake.seed_instance(seed)
    docs = []
    for name, fn in GENERATORS.items():
        for i in range(n_per_type):
            doc = fn(split)
            doc["id"] = f"{name}_{split}_{i:05d}"
            docs.append(doc)
    random.shuffle(docs)
    return docs

FOOTERS = {
    "invoice": [
        "\n\nPayment terms: net 30 days from the invoice date.\nPlease quote the invoice number on all payments.\nThank you for your business.",
        "\n\nBank transfer details are available on request.\nLate payments may be subject to a service charge.",
        "\n\nThis is a computer generated invoice and does not require a signature.",
    ],
    "purchase_order": [
        "\n\nTerms and conditions: goods must be delivered in original packaging.\nDamaged items will be returned at the supplier's expense.\nAuthorized signature: ______________________",
        "\n\nPlease acknowledge receipt of this order within two working days.\nPartial deliveries are not accepted without prior approval.",
        "\n\nAll prices are exclusive of delivery charges unless stated otherwise.",
    ],
    "email": [
        "\n\nThis message and any attachments are confidential and intended only for the addressee. If you received it by mistake, please notify the sender and delete it.",
        "\n\nPlease consider the environment before printing this email.",
        "",
    ],
    "cv": [
        "\n\nSummary: Results-driven professional with a strong record of delivering projects on time and working effectively in cross-functional teams.\nLanguages: Arabic (native), English (fluent)\nReferences available upon request.",
        "\n\nLanguages: Arabic (native), English (fluent)\nReferences available upon request.",
        "\n\nStrengths: analytical thinking, teamwork, attention to detail and a quick learning curve.",
    ],
}


def add_footer(b, doc_type):
    b.t(random.choice(FOOTERS[doc_type]))