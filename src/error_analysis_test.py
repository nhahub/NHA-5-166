import argparse
import json
from collections import Counter, defaultdict
import numpy as np
from datasets import Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer, Trainer, TrainingArguments


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_spans(tokens: list[str], tags: list[str]) -> list[tuple[str, int, int, str]]:
    """يرجع قائمة من (label, start_idx, end_idx, span_text) بنظام IOB2."""
    spans: list[tuple[str, int, int, str]] = []
    i = 0
    n = min(len(tokens), len(tags))
    while i < n:
        tag = tags[i]
        if tag.startswith("B-"):
            label = tag[2:]
            start = i
            end = i + 1
            while end < n and tags[end] == f"I-{label}":
                end += 1
            text = " ".join(tokens[start:end])
            spans.append((label, start, end, text))
            i = end
        elif tag.startswith("I-"):
            # حالة I- بدون B- سابقة
            label = tag[2:]
            start = i
            end = i + 1
            while end < n and tags[end] == f"I-{label}":
                end += 1
            text = " ".join(tokens[start:end])
            spans.append((label, start, end, text))
            i = end
        else:
            i += 1
    return spans


def align_word_predictions(word_ids, pred_label_ids, id2label: dict[int, str], num_words: int) -> list[str]:
    aligned: list[str] = []
    prev_w = None
    seen_w: set[int] = set()
    for w_id, p_id in zip(word_ids, pred_label_ids):
        if w_id is None or w_id == prev_w:
            continue
        tag = id2label[int(p_id)]
        if tag.startswith("B-") and w_id in seen_w:
            tag = "I-" + tag[2:]
        seen_w.add(w_id)
        aligned.append(tag)
        prev_w = w_id
    if len(aligned) < num_words:
        aligned.extend(["O"] * (num_words - len(aligned)))
    elif len(aligned) > num_words:
        aligned = aligned[:num_words]
    return aligned


def main():
    parser = argparse.ArgumentParser(description="Error analysis on test split for trained NER model")
    parser.add_argument("--model-dir", default="outputs/distilbert-aug-v2/model")
    parser.add_argument("--data-path", default="data/processed/final_test.jsonl")
    parser.add_argument("--focus-labels", nargs="+", default=["ORG", "LOC", "PRODUCT"])
    parser.add_argument("--max-examples-per-type", type=int, default=8)
    args = parser.parse_args()

    rows = read_jsonl(args.data_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir)
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    enc = tokenizer(
        [r["tokens"] for r in rows],
        is_split_into_words=True,
        truncation=True,
        max_length=256,
        padding=True,
        return_tensors="pt",
    )

    hf_eval = Dataset.from_dict({
        "input_ids": enc["input_ids"].tolist(),
        "attention_mask": enc["attention_mask"].tolist(),
    })

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="outputs/err_tmp",
            per_device_eval_batch_size=16,
            report_to="none",
        ),
    )

    pred_out = trainer.predict(hf_eval)
    pred_ids_batch = np.argmax(pred_out.predictions, axis=-1)

    fn_by_label = Counter()
    fp_by_label = Counter()
    type_confusion = Counter()
    examples = defaultdict(list)

    for doc_idx, row in enumerate(rows):
        tokens = row["tokens"]
        n_words = len(tokens)
        gold_tags = (row["tags"] + ["O"] * n_words)[:n_words]
        pred_tags = align_word_predictions(enc.word_ids(batch_index=doc_idx), pred_ids_batch[doc_idx], id2label, n_words)

        gold_spans = extract_spans(tokens, gold_tags)
        pred_spans = extract_spans(tokens, pred_tags)

        gold_set = {(lbl, s, e): txt for lbl, s, e, txt in gold_spans}
        pred_set = {(lbl, s, e): txt for lbl, s, e, txt in pred_spans}

        # False Negatives (موجود في gold ومش متطابق حرفياً في pred)
        for g_lbl, g_s, g_e, g_txt in gold_spans:
            if (g_lbl, g_s, g_e) not in pred_set:
                fn_by_label[g_lbl] += 1
                # هل في تنبؤ متقاطع مع نفس الحدود بس بنوع مختلف؟
                overlapping_diff_type = [
                    (p_lbl, p_txt) for (p_lbl, p_s, p_e), p_txt in pred_set.items()
                    if p_lbl != g_lbl and not (p_e <= g_s or p_s >= g_e)
                ]
                if overlapping_diff_type:
                    p_lbl, p_txt = overlapping_diff_type[0]
                    type_confusion[(g_lbl, p_lbl)] += 1
                    err_kind = f"TYPE_MISMATCH({g_lbl}->{p_lbl})"
                else:
                    err_kind = "MISSED_OR_BOUNDARY(FN)"

                if g_lbl in args.focus_labels and len(examples[(g_lbl, "FN")]) < args.max_examples_per_type:
                    examples[(g_lbl, "FN")].append({
                        "doc": doc_idx,
                        "kind": err_kind,
                        "gold_text": g_txt,
                        "context": " ".join(tokens[max(0, g_s - 4): min(n_words, g_e + 4)]),
                    })

        # False Positives (متنبأ به في pred ومش موجود في gold)
        for p_lbl, p_s, p_e, p_txt in pred_spans:
            if (p_lbl, p_s, p_e) not in gold_set:
                fp_by_label[p_lbl] += 1
                if p_lbl in args.focus_labels and len(examples[(p_lbl, "FP")]) < args.max_examples_per_type:
                    examples[(p_lbl, "FP")].append({
                        "doc": doc_idx,
                        "kind": "FALSE_POSITIVE(FP)",
                        "pred_text": p_txt,
                        "context": " ".join(tokens[max(0, p_s - 4): min(n_words, p_e + 4)]),
                    })

    print("=== Summary of Span Errors on Test ===")
    all_labels = sorted(set(fn_by_label.keys()) | set(fp_by_label.keys()))
    for lbl in all_labels:
        print(f"  {lbl:8s} | FN (missed/boundary): {fn_by_label[lbl]:3d} | FP (extra/wrong): {fp_by_label[lbl]:3d}")

    print("\n=== Top Type Confusions (Gold -> Pred) ===")
    for (g_l, p_l), cnt in type_confusion.most_common(10):
        print(f"  {g_l} -> {p_l}: {cnt}")

    print("\n=== Sample Errors for Focus Labels ===")
    for lbl in args.focus_labels:
        print(f"\n--- [{lbl}] Missed / Boundary (FN) ---")
        for ex in examples[(lbl, "FN")]:
            print(f"  doc={ex['doc']} [{ex['kind']}] gold='{ex['gold_text']}' | ctx: ...{ex['context']}...")
        print(f"--- [{lbl}] Extra / False Positive (FP) ---")
        for ex in examples[(lbl, "FP")]:
            print(f"  doc={ex['doc']} pred='{ex['pred_text']}' | ctx: ...{ex['context']}...")


if __name__ == "__main__":
    main()