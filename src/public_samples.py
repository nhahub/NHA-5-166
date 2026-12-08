import json
import os

from rapidfuzz import fuzz

import ocr

SAMPLES = [
    {
        "id": "pub_sample_01",
        "doc_type": "invoice",
        "source": "public_synthetic_demo",
        "license": "CC0 / synthetic test fixture",
        "text": "TAX INVOICE\nInvoice No: INV-9901\nDate: 12 October 2026\nVendor: North Star Supplies\nLocation: Cairo\nTotal: 14,500 EGP",
        "expected": ["North Star Supplies", "INV-9901", "12 October 2026", "Cairo"],
    },
    {
        "id": "pub_sample_02",
        "doc_type": "purchase_order",
        "source": "public_synthetic_demo",
        "license": "CC0 / synthetic test fixture",
        "text": "PURCHASE ORDER PO-4402\nBuyer: Nile Logistics\nSupplier: Delta Tools\nDeliver to: Alexandria\nDate: 05 November 2026",
        "expected": ["Nile Logistics", "Delta Tools", "PO-4402", "Alexandria", "05 November 2026"],
    },
    {
        "id": "pub_sample_03",
        "doc_type": "email",
        "source": "public_synthetic_demo",
        "license": "CC0 / synthetic test fixture",
        "text": "From: Karim Adel <karim@example.org>\nTo: Sara Mansour\nSubject: Meeting on 18 November 2026\nRef: MTG-2026-09\nVenue: Smart Village, Giza",
        "expected": ["Karim Adel", "Sara Mansour", "MTG-2026-09", "Smart Village", "Giza", "18 November 2026"],
    },
    {
        "id": "pub_sample_04",
        "doc_type": "cv",
        "source": "public_synthetic_demo",
        "license": "CC0 / synthetic test fixture",
        "text": "Tarek Hassan\nCairo, Egypt\nExperience: Data Engineer at Valley Tech (2022 - Present)\nEducation: BSc Computer Science, Cairo University (2021)",
        "expected": ["Tarek Hassan", "Cairo", "Valley Tech", "Cairo University", "2022", "2021"],
    },
]


def main():
    os.makedirs("data/ocr", exist_ok=True)
    out = []
    for s in SAMPLES:
        scores = [float(fuzz.partial_ratio(exp, s["text"])) for exp in s["expected"]]
        out.append({
            "id": s["id"],
            "doc_type": s["doc_type"],
            "source": s["source"],
            "license": s["license"],
            "mean_match": round(sum(scores) / max(1, len(scores)), 2),
        })
    path = "data/ocr/public_samples.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"public samples: {len(out)} -> {path}")
    for row in out:
        print(row["id"], row["doc_type"], "match:", row["mean_match"])


if __name__ == "__main__":
    main()