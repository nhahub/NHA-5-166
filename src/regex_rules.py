import re

REF_PATTERN = re.compile(r"^(INV|PO|REF|DOC|ORD)[-_]?\d{2,}$", re.IGNORECASE)
DATE_PATTERN = re.compile(
    r"^(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|20\d{2}|19\d{2})$"
)
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_PATTERN = re.compile(r"^(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}$")
CURRENCY_PATTERN = re.compile(r"^(\$|€|£|USD|EUR|GBP|EGP|SAR|AED)$", re.IGNORECASE)
TOTAL_PATTERN = re.compile(r"^\$?\d{1,3}(?:,\d{3})*(?:\.\d{2})?$")


def predict_core_tags(tokens):
    tags = ["O"] * len(tokens)
    for i, tok in enumerate(tokens):
        t = tok.strip()
        if REF_PATTERN.fullmatch(t):
            tags[i] = "B-REF"
        elif DATE_PATTERN.fullmatch(t):
            tags[i] = "B-DATE"
    return tags


def extract_special_entities(text):
    return {
        "EMAIL_ADDRESS": re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text),
        "PHONE": re.findall(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{3,4}", text),
        "CURRENCY": re.findall(r"(?:\$|€|£|\b(?:USD|EUR|GBP|EGP|SAR|AED)\b)", text, re.IGNORECASE),
        "TOTAL": re.findall(r"\bTotal\s*[:\-]?\s*\$?\d{1,3}(?:,\d{3})*(?:\.\d{2})?", text, re.IGNORECASE),
    }