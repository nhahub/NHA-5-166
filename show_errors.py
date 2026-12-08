import json

ids = ["gold_purchase_order_005", "gold_purchase_order_019", "gold_invoice_008"]

with open("data/gold/gold.jsonl", encoding="utf-8-sig") as f:
    for line in f:
        row = json.loads(line)
        if row["id"] in ids:
            print("=" * 60)
            print(row["id"], "| الحقيقي:", row["doc_type"])
            print("-" * 60)
            print(row["text"][:700])