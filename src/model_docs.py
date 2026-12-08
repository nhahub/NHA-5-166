import json
import os
import platform
import time

import joblib
import spacy
from gliner import GLiNER
from huggingface_hub import ModelCard

from preprocessing import preprocess
from regex_rules import predict_core_tags
from spacy_baseline import predict_tags_for_row
from train_crf import doc_to_features
from error_taxonomy import zero_shot_tags
from zero_shot_extractor import load_thresholds

GLINER_ID = "urchade/gliner_small-v2.1"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def main():
    rows = read_jsonl("data/processed/final_test.jsonl")
    ocr = {r["id"]: r for r in read_jsonl("data/ocr/ocr_records.jsonl") if r["source"] == "gold"}
    preps = {r["id"]: preprocess(ocr[r["id"]]["ocr_text"]) for r in rows}
    thresholds = load_thresholds()

    card = ModelCard.load(GLINER_ID)
    license_name = card.data.get("license", "not stated in model card")

    gliner = GLiNER.from_pretrained(GLINER_ID)
    gliner_params = sum(p.numel() for p in gliner.parameters())
    gliner_blobs = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        "models--urchade--gliner_small-v2.1", "blobs",
    )
    gliner_disk_mb = round(dir_size(gliner_blobs) / 1e6, 1) if os.path.isdir(gliner_blobs) else None

    nlp = spacy.load("en_core_web_md")
    spacy_disk_mb = round(dir_size(str(nlp.path)) / 1e6, 1) if getattr(nlp, "path", None) else None
    crf = joblib.load("models/crf_model.joblib")
    crf_disk_mb = round(os.path.getsize("models/crf_model.joblib") / 1e6, 2)

    timings = {}

    def run(name, fn):
        start = time.perf_counter()
        for r in rows:
            fn(r)
        timings[name] = round(time.perf_counter() - start, 2)
        print(f"{name:<12}{timings[name]:>8} s for {len(rows)} documents")

    run("rules", lambda r: predict_core_tags(preps[r["id"]]["tokens"]))
    run("spacy", lambda r: predict_tags_for_row(nlp, preps[r["id"]]["tokens"]))
    run("crf", lambda r: crf.predict([doc_to_features(preps[r["id"]])]))
    run("zero_shot", lambda r: zero_shot_tags(
        gliner, preps[r["id"]], ocr[r["id"]]["ocr_text"], r["doc_type"], thresholds))

    result = {
        "gliner": {"model": GLINER_ID, "license": license_name,
                   "parameters": gliner_params, "disk_mb": gliner_disk_mb},
        "spacy": {"model": "en_core_web_md", "disk_mb": spacy_disk_mb},
        "crf": {"disk_mb": crf_disk_mb},
        "runtime_seconds_80_docs": timings,
        "comprehend": "not timed: responses were cached, so no live API latency was measured",
        "hardware": {"platform": platform.platform(), "processor": platform.processor()},
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/model_docs.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("\nSaved -> reports/model_docs.json")


if __name__ == "__main__":
    main()