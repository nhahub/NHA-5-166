# Week 5 Final Report — Transformer, Baselines, Zero-Shot & Hybrid Policy

## 1. Execution & Environment Notes

- **AWS SageMaker GPU Quota:** Rejected; training, evaluation, error analysis, and Hybrid policy logging were executed locally inside the project `venv` with experiment tracking recorded in MLflow (`sqlite:///mlflow.db`, experiment: `week5_hybrid_ner`).
- **Environment Dependencies (`requirements.txt`):** Refreshed from the active Python 3.11 environment using `pip freeze`. This is a snapshot of the installed environment, not a minimal curated dependency list.
- **Approved Fine-Tuned Model:** `outputs/distilbert-aug-v2/model` (trained on `1,636` augmented training samples).
  - **Validation (`reports/distilbert_aug_v2_val.json`):** Micro F1 = `0.9758` (`Precision = 0.9782`, `Recall = 0.9735`).
  - **Clean Test (`reports/distilbert_aug_v2_test.json`):** Micro F1 = `0.7789` (`Precision = 0.7647`, `Recall = 0.7935`).
  - **OCR Test (`reports/distilbert_aug_v2_ocr_test.json`):** Micro F1 = `0.7589` (`Precision = 0.7417`, `Recall = 0.7770`).

## 2. Error Analysis: DistilBERT (`v2`) vs. CRF

- **Improvements over CRF:**
  - `PER` false positives dropped sharply compared to CRF (`118` FPs in CRF vs. `29` FPs in `distilbert-aug-v2`, reaching F1 = `0.8619` on clean test).
  - `ORG` recall improved substantially over CRF (F1 = `0.5685` vs. `0.2938` in CRF).
  - `DATE` reached F1 = `0.9639` on clean test (`Recall = 0.9866`).
- **Remaining Boundary & Type Confusions:**
  - Partial/boundary splits on multi-token `PRODUCT` names/codes (e.g., `Epson EcoTank L3250`, `Bosch GBH 2 - 26`), `ORG` suffixes/prefixes, and `LOC` phrases.
  - Top type confusions on clean test: `LOC -> ORG` (`21`), `ORG -> PER` (`9`), `REF -> DATE` (`8`), `ORG -> LOC` (`6`), `PER -> ORG` (`6`).

## 3. Track 2 (Zero-Shot) & Hybrid Merging Policy (`src/hybrid_policy.py`)

- **Hybrid Evaluation Scope (`hybrid_v1`):** Evaluated end-to-end using `DistilBERT-aug-v2 + Regex` without `GLiNER` (Clean Test Micro F1 = `0.7388`, OCR Test Micro F1 = `0.7191`).

**Table note:** In the OCR table, Regex + spaCy, CRF, and dslim/bert-base-NER were not evaluated on OCR data; `—` does not mean a zero score. In the clean table, `—` indicates an unavailable or unreported label metric.

- **Track Strengths:** Zero-shot (`GLiNER + Regex`) shows strong `ORG` (`0.8218` clean / `0.8100` OCR) and `PER` (`0.9167` clean / `0.9016` OCR) scores and strong invoice performance, while fine-tuned `DistilBERT (v2)` leads on `DATE`, `PRODUCT`, and `REF`.
- **Hybrid Policy (`hybrid_v1`):**
  - Evaluated pipeline: `DistilBERT-aug-v2 + Regex` only. GLiNER and AnalyzeExpense are not included in the reported Hybrid test scores (`gliner_included=false`, `analyze_expense_included=false`). The pipeline records `conflict_flag` / `conflicts`.
  - **Evaluation Status:** Evaluated end-to-end using `DistilBERT-aug-v2 + Regex` without `GLiNER` (Clean Test Micro F1 = `0.7388`, OCR Test Micro F1 = `0.7191`).

## 4. Final Comparison Table (Test Split — Clean then OCR)

### Clean Test

| Model                                       |  PER   |  ORG   |  LOC   |  DATE  | PRODUCT |  REF   | Micro F1 |
| :------------------------------------------ | :----: | :----: | :----: | :----: | :-----: | :----: | :------: |
| Regex + spaCy (`rules_test`)                | 0.0000 | 0.0000 | 0.0000 | 0.4636 | 0.0000  | 0.2286 |  0.2164  |
| CRF (`crf_test`)                            | 0.5898 | 0.2938 | 0.7143 | 0.8138 |    —    |   —    |  0.6502  |
| Amazon Comprehend + Regex                   | 0.8923 | 0.6476 | 0.6711 | 0.8822 | 0.0421  | 0.2286 |  0.6779  |
| dslim/bert-base-NER (3 labels)              |   —    | 0.6544 | 0.7630 |   —    |    —    |   —    |  0.7364  |
| Fine-tuned DistilBERT (`distilbert-aug-v2`) | 0.8619 | 0.5685 | 0.7468 | 0.9639 | 0.7229  | 0.7759 |  0.7789  |
| Zero-shot (GLiNER + Regex)                  | 0.9167 | 0.8218 | 0.7351 | 0.8380 | 0.3043  | 0.6392 |  0.7698  |
| Hybrid (`hybrid_v1`, DistilBERT+Regex)      | 0.7919 | 0.5171 | 0.7375 | 0.9579 | 0.6596  | 0.7438 |  0.7388  |

### OCR Test

| Model                                       |  PER   |  ORG   |  LOC   |  DATE  | PRODUCT |  REF   | Micro F1 |
| :------------------------------------------ | :----: | :----: | :----: | :----: | :-----: | :----: | :------: |
| Regex + spaCy                               |   —    |   —    |   —    |   —    |    —    |   —    |    —     |
| CRF                                         |   —    |   —    |   —    |   —    |    —    |   —    |    —     |
| Amazon Comprehend + Regex                   | 0.8821 | 0.6262 | 0.6711 | 0.8443 | 0.0400  | 0.2286 |  0.6559  |
| dslim/bert-base-NER (3 labels)              |   —    |   —    |   —    |   —    |    —    |   —    |    —     |
| Fine-tuned DistilBERT (`distilbert-aug-v2`) | 0.8508 | 0.5616 | 0.7564 | 0.9431 | 0.6133  | 0.7350 |  0.7589  |
| Zero-shot (GLiNER + Regex)                  | 0.9016 | 0.8100 | 0.7444 | 0.7986 | 0.2154  | 0.6139 |  0.7591  |
| Hybrid (`hybrid_v1`, DistilBERT+Regex)      | 0.7817 | 0.5109 | 0.7468 | 0.9373 | 0.5684  | 0.7049 |  0.7191  |

## 5. Dataset Split and Evaluation Caveats

- **Training set:** 1,600 synthetic documents.
- **Validation set:** 400 synthetic documents.
- **Test set:** 80 manually written Gold documents.
- The average token counts differ: 74.2 for training, 81.2 for validation, and 38.7 for test.
- No exact duplicate IDs or identical normalized texts were detected across the three splits. This check does not rule out partial or semantic overlap.
- The difference in data source, document count, and text length may contribute to the validation-to-test performance gap. It should not be treated as the only proven cause.
- The test set must remain reserved for final evaluation and must not be used for model tuning or threshold selection.


## 6. Automated Tests

- Test command: `py -3.11 -m pytest tests -v`
- Result: **47 passed, 0 failed**.
- One non-blocking warning related to the deprecated PyMuPDF (`fitz`) API.

## 7. OCR Character Error Analysis

- Analysis script: `src/ocr_error_classes.py`
- Documents compared: 80.
- Missing OCR records: 0.
- Total classified OCR differences: 32.

| Error Type | Count |
| :--- | ---: |
| Case changes | 22 |
| Deleted characters | 4 |
| l / 1 or similar character confusion | 4 |
| Split words | 1 |
| Other | 1 |
| **Total** | **32** |

- The results are saved in `reports/ocr_error_classes.json`.
- The remaining `other` example is `RF-3320` versus `RF 3320`, which represents a hyphen/spacing difference.

