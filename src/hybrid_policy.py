
import json
import os
import re
import sys

sys.path.insert(0, "src")

try:
    import mlflow
    from mlflow_helper import TRACKING_URI
except Exception:
    mlflow = None
    TRACKING_URI = "sqlite:///mlflow.db"


MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

DATE_PATTERNS = [
    r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    r"\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b",
    rf"\b{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,\s*\d{{2,4}})?\b",
    rf"\b\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH}\.?(?:,?\s*\d{{4}})?\b",
]

REF_PATTERNS = [
    r"\b(?:INV|ORD|PO|REF|TX|RF|BILL)[-_#]?\s*\d{2,10}(?:-\d{1,10})*\b",
]

def extract_regex_candidates(text: str) -> list[dict]:
    hits = []

    for pattern in DATE_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            hits.append({
                "label": "DATE",
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
                "source": "regex",
            })

    for pattern in REF_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            hits.append({
                "label": "REF",
                "text": match.group(0),
                "start": match.start(),
                "end": match.end(),
                "source": "regex",
            })

    return hits


def merge_hybrid_entities(
    text: str,
    distilbert_ents: list[dict],
    gliner_ents: list[dict] | None = None,
    expense_ents: list[dict] | None = None,
    doc_type: str = "",
) -> dict:
    gliner_ents = gliner_ents or []
    expense_ents = expense_ents or []

    regex_ents = extract_regex_candidates(text)

    merged = []
    conflicts = []

    # 1. DistilBERT entities are the base predictions.
    for ent in distilbert_ents:
        merged.append({
            "label": ent["label"],
            "text": ent["text"],
            "start": ent.get("start"),
            "end": ent.get("end"),
            "source": "distilbert_aug_v2",
            "conflict_flag": False,
        })

    # 2. Regex overrides overlapping DATE and REF predictions.
    for regex_ent in regex_ents:
        overlapped = [
            entity for entity in merged
            if entity.get("start") is not None
            and entity.get("end") is not None
            and not (
                regex_ent["end"] <= entity["start"]
                or regex_ent["start"] >= entity["end"]
            )
        ]

        for entity in overlapped:
            if (
                entity["label"] != regex_ent["label"]
                or (entity["start"], entity["end"])
                != (regex_ent["start"], regex_ent["end"])
            ):
                entity["conflict_flag"] = True
                conflicts.append({
                    "type": "regex_override_conflict",
                    "existing": entity,
                    "incoming": regex_ent,
                })

        merged = [
            entity for entity in merged
            if not (
                entity.get("start") is not None
                and entity.get("end") is not None
                and not (
                    regex_ent["end"] <= entity["start"]
                    or regex_ent["start"] >= entity["end"]
                )
            )
        ]

        merged.append({
            "label": regex_ent["label"],
            "text": regex_ent["text"],
            "start": regex_ent["start"],
            "end": regex_ent["end"],
            "source": "regex",
            "conflict_flag": bool(overlapped),
        })

    # 3. Optional GLiNER / AnalyzeExpense integration.
    extra_sources = [("gliner", gliner_ents)]

    if doc_type.lower() == "invoice":
        extra_sources.append(("analyze_expense", expense_ents))

    core_labels = {"PER", "ORG", "LOC", "DATE", "PRODUCT", "REF"}

    for source_name, source_entities in extra_sources:
        for candidate in source_entities:
            label = candidate.get("label", "")
            start = candidate.get("start")
            end = candidate.get("end")

            overlapped = [
                entity for entity in merged
                if start is not None
                and end is not None
                and entity.get("start") is not None
                and entity.get("end") is not None
                and not (
                    end <= entity["start"]
                    or start >= entity["end"]
                )
            ]

            if overlapped:
                for entity in overlapped:
                    if entity["label"] != label:
                        entity["conflict_flag"] = True
                        conflicts.append({
                            "type": f"{source_name}_type_conflict",
                            "existing": entity,
                            "incoming": {
                                **candidate,
                                "source": source_name,
                            },
                        })

                if label not in core_labels:
                    merged.append({
                        **candidate,
                        "source": source_name,
                        "conflict_flag": True,
                    })

            else:
                if label not in core_labels or source_name == "analyze_expense":
                    merged.append({
                        **candidate,
                        "source": source_name,
                        "conflict_flag": False,
                    })

    return {
        "entities": merged,
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
    }


def log_hybrid_to_mlflow(
    summary_path: str = "reports/hybrid_policy_summary.json",
):
    clean_path = "reports/hybrid_clean_test.json"
    ocr_path = "reports/hybrid_ocr_test.json"

    # Read actual Hybrid evaluation results.
    for path in (clean_path, ocr_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing Hybrid evaluation result: {path}. "
                "Run eval_hybrid.py first."
            )

    with open(clean_path, encoding="utf-8") as file:
        clean_res = json.load(file)

    with open(ocr_path, encoding="utf-8") as file:
        ocr_res = json.load(file)

    policy_doc = {
        "policy_name": "hybrid_v1",
        "evaluation_components": "distilbert_aug_v2 + regex",
        "core_6_labels_policy": (
            "DistilBERT-aug-v2 base spans; "
            "Regex overrides overlapping REF/DATE patterns; "
            "GLiNER and AnalyzeExpense are not included in this evaluation"
        ),
        "gliner_included": False,
        "analyze_expense_included": False,
        "training_constraint": (
            "AWS SageMaker GPU quota rejected; "
            "trained and evaluated locally"
        ),
        "clean_test_f1": clean_res["f1"],
        "clean_test_precision": clean_res["precision"],
        "clean_test_recall": clean_res["recall"],
        "ocr_test_f1": ocr_res["f1"],
        "ocr_test_precision": ocr_res["precision"],
        "ocr_test_recall": ocr_res["recall"],
    }

    os.makedirs(os.path.dirname(summary_path) or ".", exist_ok=True)

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(policy_doc, file, indent=2, ensure_ascii=False)

    # MLflow logging is handled by eval_hybrid.py.
    # This function only updates the policy summary.

    print("Saved ->", summary_path)
    print(json.dumps(policy_doc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    log_hybrid_to_mlflow()
