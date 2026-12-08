import hashlib
import json
import os

import boto3
from botocore.exceptions import ClientError

import gold
from mlflow_helper import S3_BUCKET, compute_ner_metrics, log_experiment_run
from regex_rules import REF_PATTERN

COMPREHEND_MAP = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG",
    "LOCATION": "LOC",
    "DATE": "DATE",
    "COMMERCIAL_ITEM": "PRODUCT",
}

MAX_UTF8_BYTES = 4500


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_tokens_into_chunks(tokens, max_bytes=MAX_UTF8_BYTES):
    chunks = []
    cur_tokens = []
    cur_start = 0
    cur_bytes = 0

    for i, tok in enumerate(tokens):
        piece = tok if not cur_tokens else " " + tok
        piece_bytes = len(piece.encode("utf-8"))
        if cur_tokens and (cur_bytes + piece_bytes > max_bytes):
            text = " ".join(cur_tokens)
            chunks.append((cur_start, i - 1, text))
            cur_tokens = [tok]
            cur_start = i
            cur_bytes = len(tok.encode("utf-8"))
        else:
            cur_tokens.append(tok)
            cur_bytes += piece_bytes

    if cur_tokens:
        chunks.append((cur_start, len(tokens) - 1, " ".join(cur_tokens)))
    return chunks


def project_entities_to_tokens(tokens, start_idx, chunk_text, entities):
    tags = ["O"] * len(tokens)
    char_to_tok = []
    pos = 0
    for offset, tok in enumerate(tokens):
        idx_in_chunk = chunk_text.find(tok, pos)
        if idx_in_chunk == -1:
            idx_in_chunk = pos
        end_in_chunk = idx_in_chunk + len(tok)
        char_to_tok.append((start_idx + offset, idx_in_chunk, end_in_chunk))
        pos = end_in_chunk

    for ent in entities:
        mapped = COMPREHEND_MAP.get(ent.get("Type"))
        if mapped not in gold.CORE_LABELS:
            continue
        b_off = ent.get("BeginOffset", 0)
        e_off = ent.get("EndOffset", 0)
        matched_indices = [
            tok_idx
            for tok_idx, c_start, c_end in char_to_tok
            if max(c_start, b_off) < min(c_end, e_off)
        ]
        for k, tok_idx in enumerate(matched_indices):
            if tags[tok_idx] == "O":
                tags[tok_idx] = f"B-{mapped}" if k == 0 else f"I-{mapped}"

    for tok_idx in range(start_idx, start_idx + len(tokens)):
        if REF_PATTERN.fullmatch(tokens[tok_idx].strip()):
            tags[tok_idx] = "B-REF"

    return tags


def main():
    test_rows = read_jsonl("data/processed/final_test.jsonl")
    payload_fingerprint = hashlib.sha256(
        json.dumps([r["tokens"] for r in test_rows], ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    os.makedirs("reports/comprehend_cache", exist_ok=True)
    local_cache_path = f"reports/comprehend_cache/test_{payload_fingerprint}.json"
    s3_key = f"comprehend_cache/test_{payload_fingerprint}.json"
    s3 = boto3.client("s3")

    cached_responses = None
    if os.path.exists(local_cache_path):
        with open(local_cache_path, encoding="utf-8") as f:
            cached_responses = json.load(f)
        print("Loaded Comprehend responses from local cache.")
    else:
        try:
            obj = s3.get_object(Bucket=S3_BUCKET, Key=s3_key)
            cached_responses = json.loads(obj["Body"].read().decode("utf-8"))
            with open(local_cache_path, "w", encoding="utf-8") as f:
                json.dump(cached_responses, f, indent=2, ensure_ascii=False)
            print("Loaded Comprehend responses from S3 cache.")
        except ClientError:
            cached_responses = None

    api_calls = 0
    total_chars_sent = 0

    if cached_responses is None:
        comprehend = boto3.client("comprehend", region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))
        cached_responses = []

        for row_idx, r in enumerate(test_rows):
            chunks = split_tokens_into_chunks(r["tokens"])
            row_chunk_results = []
            for s_idx, e_idx, chunk_text in chunks:
                if not chunk_text.strip():
                    row_chunk_results.append({"start": s_idx, "end": e_idx, "text": chunk_text, "entities": []})
                    continue
                resp = comprehend.detect_entities(Text=chunk_text, LanguageCode="en")
                api_calls += 1
                total_chars_sent += len(chunk_text)
                row_chunk_results.append({
                    "start": s_idx,
                    "end": e_idx,
                    "text": chunk_text,
                    "entities": resp.get("Entities", []),
                })
            cached_responses.append({"row_index": row_idx, "chunks": row_chunk_results})

        with open(local_cache_path, "w", encoding="utf-8") as f:
            json.dump(cached_responses, f, indent=2, ensure_ascii=False)
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=s3_key,
            Body=json.dumps(cached_responses, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )
        print(f"Called Comprehend API ({api_calls} chunks, {total_chars_sent} chars) and cached locally + S3.")

    test_preds = []
    for r, item in zip(test_rows, cached_responses):
        row_tags = ["O"] * len(r["tokens"])
        for ch in item["chunks"]:
            sub_tokens = r["tokens"][ch["start"] : ch["end"] + 1]
            sub_tags = project_entities_to_tokens(sub_tokens, ch["start"], ch["text"], ch["entities"])
            for idx, t in enumerate(sub_tags):
                if t != "O":
                    row_tags[ch["start"] + idx] = t
        test_preds.append(row_tags)

    test_eval = compute_ner_metrics(test_rows, test_preds)

    os.makedirs("reports", exist_ok=True)
    report_path = "reports/baseline_comprehend_test.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(test_eval, f, indent=2)

    log_experiment_run(
        experiment_name="baseline_comprehend",
        run_name="comprehend_test_cached",
        params={
            "model": "aws_comprehend_detect_entities",
            "api_calls": api_calls,
            "chars_sent": total_chars_sent,
            "s3_cache_key": s3_key,
        },
        metrics={
            "test_precision": test_eval["overall"]["precision"],
            "test_recall": test_eval["overall"]["recall"],
            "test_f1": test_eval["overall"]["f1"],
        },
        per_entity=test_eval["per_entity"],
        artifacts=[report_path, local_cache_path],
        extra_dicts={"test_per_entity.json": test_eval["per_entity"]},
    )

    print("Comprehend baseline (test overall):", test_eval["overall"])


if __name__ == "__main__":
    main()