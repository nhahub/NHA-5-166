# Document Entity Extraction

AI-powered document entity extraction (NLP / NER) on AWS. The system takes an image, a PDF, or raw text of a business document (invoice, purchase order, email/letter, CV) and returns a JSON with the document type and the extracted entities.

## 1. Problem

Business documents arrive in different formats and layouts. Extracting the key fields (names, dates, references, totals, ...) by hand is slow. This project builds a pipeline that classifies the document, extracts entities, and validates them against the OCR text.

## 2. Data

All data is **synthetic** (Faker + templates), rendered to PDF/PNG with reportlab and PIL. No real personal data is used.

- 4 document types: Invoice, Purchase Order, Business Email/Letter, CV
- 6 base entities: PER, ORG, LOC, DATE, PRODUCT, REF
- Type-specific entities (e.g. TOTAL, DUE_DATE, SKILL, UNIVERSITY)
- Split by template (train / validation / held-out test) to avoid leakage
- Gold test set: 120 documents (30 per type)

## 3. Pipeline

```
File (PNG / JPG / PDF)
  -> OCR (pdfplumber for text PDFs, Textract for images/scans)
  -> Document type classification (TF-IDF + Logistic Regression)
  -> Path 1: trained NER (CRF, DistilBERT)
  -> Path 2: zero-shot NER (GLiNER) + Textract AnalyzeExpense + Regex
  -> Merge + validation (each span must exist in the OCR text)
  -> JSON + annotated image (overlay)
```

Modes (`--mode`): `trained`, `zeroshot`, `hybrid` (default).

## 4. AWS architecture and cost

| Service | Use |
|---|---|
| S3 | Data, models, OCR output |
| Textract | OCR and AnalyzeExpense (invoices) |
| Comprehend | Baseline NER (DetectEntities) |
| SageMaker | DistilBERT training (Spot) and a Serverless Endpoint test |
| IAM + Budgets + Cost Explorer | Security and cost control |

Region: `us-east-1`. Budget: $100. Actual cost (from Cost Explorer): **TBD**.

Not used (cost / account limits): real-time endpoints, NAT Gateway, Custom Comprehend, Bedrock.

## 5. Results

Test set, same documents for all models.

| Model | PER | ORG | LOC | DATE | PRODUCT | REF | Micro F1 |
|---|---|---|---|---|---|---|---|
| Regex + spaCy | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| CRF | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Amazon Comprehend + Regex | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| dslim/bert-base-NER (3 types) | TBD | TBD | TBD | - | - | - | TBD |
| Fine-tuned DistilBERT | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Zero-shot (GLiNER + Regex) | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Hybrid | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

Document type classifier accuracy: TBD.
Evaluation: seqeval, strict entity-level, IOB2.

## 6. Error analysis

Error taxonomy: boundary, type confusion, missed, spurious, format variation.

Example: in `invoice_00000`, the phrase "invoice number" was labeled `REF` by GLiNER (source: `zero_shot`). This is a false positive, not a Regex match.

Full error counts per model: TBD.

## 7. SageMaker Serverless Endpoint

The fine-tuned DistilBERT was packaged (`model.tar.gz`, ~230 MB), uploaded to S3, and deployed as a SageMaker **Serverless Endpoint** (3072 MB, max concurrency 2). The endpoint was created successfully and reached `InService`.

**Known issue:** the first `InvokeEndpoint` call returned HTTP 400 (`At least one input is required`). The likely cause is that the container used its default handler instead of our `inference.py`, but this was not confirmed (the CloudWatch logs did not include the full traceback). It was not resolved in the available time, so the endpoint was deleted after the test. The demo and pipeline run on the local model (`outputs/distilbert-aug-v2/model`).

Deploy script: `src/deploy_endpoint.py` (`--delete` removes the endpoint and config).

## 8. Limitations

- Synthetic data only; real documents may be noisier and more varied.
- Bedrock is not available on the account, so Path 2 has no LLM step.
- Custom Comprehend was not used (cost).
- Endpoint invocation issue described above.
- Zero-shot path can produce false positives (see error analysis).

## 9. Future work

- Fix the endpoint handler and test invocation end to end.
- Add an LLM-based extractor if Bedrock becomes available.
- Evaluate on real, anonymized documents.
- Larger and more varied templates.

## 10. How to run

Python 3.11, Windows, from the project folder:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\app.py
```

Open `http://127.0.0.1:7860`, upload a file from `examples/`, choose the path (Trained / Zero-shot / Hybrid).

Command line: `python src\pipeline.py --help`

Notes:
- The Zero-shot and Hybrid paths need AWS credentials (Textract). Run `aws configure` with your own IAM user. Never commit keys.
- First GLiNER run downloads ~600 MB.

## 11. Examples

`examples/` contains 8 input/output JSON files (2 per document type).
## Model
1. Download model.tar.gz from https://github.com/nhahub/NHA-5-166/releases/tag/v1.0
2. Extract it into outputs/distilbert-aug-v2/model/
