import argparse
import json
import os
import time

import boto3


def get_region():
    env_region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
    if env_region:
        return env_region
    if os.path.exists(".env"):
        with open(".env", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("AWS_DEFAULT_REGION="):
                    return s.split("=", 1)[1].strip().strip('"').strip("'")
    return "us-east-1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expense-limit", type=int, default=30)
    parser.add_argument("--skip-expense", action="store_true")
    args = parser.parse_args()

    with open("data/ocr/ocr_manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)

    items = manifest[: args.limit] if args.limit > 0 else manifest
    region = get_region()
    client = boto3.client("textract", region_name=region)

    raw_dir = "data/ocr/raw_detect"
    exp_dir = "data/ocr/raw_expense"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(exp_dir, exist_ok=True)

    detect_done = 0
    detect_skipped = 0
    for item in items:
        out_path = os.path.join(raw_dir, f"{item['id']}.json")
        if os.path.exists(out_path):
            detect_skipped += 1
            continue
        with open(item["png_path"], "rb") as img_f:
            resp = client.detect_document_text(Document={"Bytes": img_f.read()})
        resp.pop("ResponseMetadata", None)
        with open(out_path, "w", encoding="utf-8") as out_f:
            json.dump(resp, out_f, ensure_ascii=False)
        detect_done += 1
        time.sleep(0.1)

    expense_done = 0
    expense_skipped = 0
    if not args.skip_expense and args.expense_limit > 0:
        inv_items = [x for x in items if x["doc_type"] == "invoice"][: args.expense_limit]
        for item in inv_items:
            out_path = os.path.join(exp_dir, f"{item['id']}.json")
            if os.path.exists(out_path):
                expense_skipped += 1
                continue
            with open(item["png_path"], "rb") as img_f:
                resp = client.analyze_expense(Document={"Bytes": img_f.read()})
            resp.pop("ResponseMetadata", None)
            with open(out_path, "w", encoding="utf-8") as out_f:
                json.dump(resp, out_f, ensure_ascii=False)
            expense_done += 1
            time.sleep(0.1)

    print(
        f"detect: new={detect_done}, skipped={detect_skipped} | "
        f"expense: new={expense_done}, skipped={expense_skipped} | region={region}"
    )


if __name__ == "__main__":
    main()