import argparse
import json
import os
import random


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_span_tags(words: list[str], label: str) -> list[str]:
    if not words:
        return []
    return [f"B-{label}"] + [f"I-{label}"] * (len(words) - 1)


def build_sample(tokens: list[str], tags: list[str]) -> dict:
    return {"tokens": tokens, "tags": tags}


def main():
    parser = argparse.ArgumentParser(description="Add targeted short/varied samples for ORG, LOC, PRODUCT")
    parser.add_argument("--input", default="data/processed/final_train.jsonl")
    parser.add_argument("--output", default="data/processed/final_train_aug.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base_rows = read_jsonl(args.input)

    orgs_multi = [
        ["Nile", "Delta", "Packaging", "LLC"],
        ["Al", "Amal", "Medical", "Supplies"],
        ["Delta", "Barcode", "Systems"],
        ["Aqua", "Blue", "Diving", "Centre"],
        ["Tanta", "Textile", "Mills"],
        ["Cotton", "Line", "Garments"],
        ["Alpine", "Cooling", "Systems"],
        ["Beni", "Hassan", "Hospital"],
        ["Sahara", "Office", "Solutions"],
        ["Horus", "Dental", "Clinic"],
        ["Al", "Noor", "Publishing"],
        ["Karnak", "Stationery"],
    ]

    locs_varied = [
        (["Tenth", "of", "Ramadan", "City"], "LOC"),
        (["Beni", "Suef"], "LOC"),
        (["Sheikh", "Zayed", "City"], "LOC"),
        (["Port", "Said"], "LOC"),
        (["Zagazig"], "LOC"),
        (["Heliopolis"], "LOC"),
        (["New", "Cairo"], "LOC"),
        (["Kuwait", "City"], "LOC"),
        (["Aswan"], "LOC"),
        (["Hurghada"], "LOC"),
        (["Fayoum"], "LOC"),
        (["Minya"], "LOC"),
    ]

    products_varied = [
        (["Brother", "HL", "-", "L2350DW"], "PRODUCT"),
        (["Epson", "EcoTank", "L3250"], "PRODUCT"),
        (["Bosch", "GBH", "2", "-", "26"], "PRODUCT"),
        (["Carrier", "42QHC"], "PRODUCT"),
        (["Dahua", "IPC", "-", "HFW2431"], "PRODUCT"),
        (["Icom", "IC", "-", "M330"], "PRODUCT"),
        (["Grundfos", "CR", "10", "-", "5"], "PRODUCT"),
        (["Asus", "Zenbook", "14"], "PRODUCT"),
        (["Xerox", "B230"], "PRODUCT"),
        (["HP", "ProBook", "450", "G9"], "PRODUCT"),
    ]

    templates = [
        # جمل قصيرة فيها ORG + LOC واضحة
        lambda o, l, p: (
            ["Vendor", ":", *o, ",", *l, ".", "Item", ":", "2", "x", *p, "."],
            ["O", "O", *make_span_tags(o, "ORG"), "O", *make_span_tags(l, "LOC"), "O", "O", "O", "O", "O", "O", *make_span_tags(p, "PRODUCT"), "O"],
        ),
        # جمل تفصل بين LOC و ORG عشان ما يتلخبطوش
        lambda o, l, p: (
            ["Delivered", "to", *l, "warehouse", "for", *o, "."],
            ["O", "O", *make_span_tags(l, "LOC"), "O", "O", *make_span_tags(o, "ORG"), "O"],
        ),
        # جمل تفصل بين PRODUCT و ORG عشان ما يتلخبطوش
        lambda o, l, p: (
            ["Order", "includes", *p, "supplied", "by", *o, "in", *l, "."],
            ["O", "O", *make_span_tags(p, "PRODUCT"), "O", "O", *make_span_tags(o, "ORG"), "O", *make_span_tags(l, "LOC"), "O"],
        ),
        # جملة قصيرة فيها LOC و ORG ورا بعض بفواصل
        lambda o, l, p: (
            ["Client", ":", *o, "|", "Branch", ":", *l],
            ["O", "O", *make_span_tags(o, "ORG"), "O", "O", "O", *make_span_tags(l, "LOC")],
        ),
    ]

    synthetic_rows: list[dict] = []
    for _ in range(args.repeats):
        for o in orgs_multi:
            l, _ = rng.choice(locs_varied)
            p, _ = rng.choice(products_varied)
            tpl = rng.choice(templates)
            toks, tgs = tpl(o, l, p)
            synthetic_rows.append(build_sample(toks, tgs))

    combined = list(base_rows) + synthetic_rows
    rng.shuffle(combined)
    write_jsonl(args.output, combined)

    print(f"Base train samples: {len(base_rows)}")
    print(f"Added synthetic samples: {len(synthetic_rows)}")
    print(f"Total augmented train samples: {len(combined)} -> {args.output}")


if __name__ == "__main__":
    main()