# PROJECT_STATE

Last updated: 2026-12-06 (Week 2, Day 3 complete)
Legend: [DONE] verified in conversation output | [UNVERIFIED] reported or inferred, output not shown | [PLANNED] not started

## 1. Project overview

- Project: AI-Powered Document Entity Extraction System (NLP/NER), 6-week plan, AWS Free Plan ($100 credits), developed in VS Code on Windows 11.
- Input: image, PDF or text of a document. Output: JSON with doc type and entities, plus an image with highlighted entities (Gradio demo, Week 6).
- Document types (4): invoice, purchase_order, email, cv. CV data is synthetic only.
- Core entities (6, trained models): PER, ORG, LOC, DATE, PRODUCT, REF. Scheme: IOB2.
- Extra entities (per doc type, Track 2): DUE_DATE, QUANTITY, UNIT_PRICE, TAX, TOTAL, CURRENCY, BUYER, SUPPLIER, DELIVERY_ADDRESS, DELIVERY_DATE, SENDER, RECIPIENT, SUBJECT, EMAIL_ADDRESS, PHONE, JOB_TITLE, DEGREE, UNIVERSITY, SKILL.
- Track 1 (trained): CRF, DistilBERT, doc-type classifier. Baselines: regex, spaCy en_core_web_md, Amazon Comprehend, dslim/bert-base-NER.
- Track 2 (no LLM): GLiNER zero-shot + Textract AnalyzeExpense + Regex. Bedrock removed from the plan (see Known issues).
- Splits: train = 7 templates/type, validation = 3 held-out templates/type (generator), test = hand-written gold set (never trained or tuned on).
- Roadmap: Claude Doc https://claude.ai/artifact/87bG7VP34uQKMmALbMDDEm
- Environment: Python 3.11.9 venv at C:\dev\doc-entity-extraction, branch main, private GitHub repo `doc-entity-extraction` (personal account, noreply commit email), S3 bucket `doc-entity-extraction-18652` (us-east-1).

## 2. Week 1 (completed 2026-12-05)

- [DONE] Day 1: project folder, venv, .gitignore, git init (main), VS Code interpreter, libs batch 1 (spacy, nltk, scikit-learn, sklearn-crfsuite, faker, pandas, matplotlib, seaborn, rapidfuzz, pytest) + en_core_web_md, batch 2 (boto3, reportlab, pillow, pymupdf, pdfplumber), requirements.txt (94 lines), S3 bucket + prefixes (raw, synthetic, gold, images, ocr, processed, models, mlruns), first commit 37f73c6, push to GitHub.
- [DONE] Day 2: src/try_spacy.py (spaCy mislabels REF as CARDINAL/ORG, splits PRODUCT boundaries, EGP as ORG), reports/annotation_guidelines.md, commit ef18a2a. Decisions: "Cairo Office" -> ORG=company + LOC=city, "Office" stays O; "the" excluded from LOC; each year in a CV is its own DATE; amounts/quantities/emails/phones are outside the 6 core labels.
- [DONE] Days 3-4: lists.py, builder.py (offsets recorded at insertion, verify()), formats.py, generator.py (4 doc types, 5 templates each, core + extra labels), make_data.py, tests; commit ed77c3b.
- [DONE] Day 5: bio.py (tokenize, to_bio, bio_to_spans), inspect_bio.py, 20-doc manual review (core labels correct). Fixed "Ltd." tokenization. Fixed product names (C920, Odyssey G5) and neutral titles (Dr., Eng.). Commit [UNVERIFIED hash, inferred e508dc7].
- [DONE] Day 6: renderer.py (3 layouts: clean, serif, mono; headings, tables, title line; scan-like degrade), render_samples.py, footer sentences in generator, test_renderer.py; commit 16ee759.
- [DONE] Day 7: batch1.jsonl (1,000 docs, seed 2026, 250/type), batch1_bio.jsonl (bad 0, tokens mean 75 / max 116), export_bio.py, render_all.py (1,000 PDFs, 100 degraded scans), S3 upload (1,111 objects, 13.7 MB); commit 90a1489.
- [DONE] Week 1 summary PDF (outside repo): Week1_Summary_Document_Entity_Extraction.pdf.

## 3. Week 2 progress (through Day 3)

- [DONE] Days 1-2: templates 5 -> 10 per type; validation templates held out: inv*h, inv_i, inv_j, po_h, po_i, po_j, em_h, em_i, em_j, cv_h, cv_i, cv_j. Added pick_templates, split argument on all 4 generators, generate_batch(n_per_type, seed, split) with ids `{type}*{split}\_{i:05d}`, make_data.py --split, distinct_product, 3-item templates (inv_h, po_h).
  - train.jsonl: 1,600 docs (400/type, 28 templates, seed 2026). val.jsonl: 400 docs (100/type, 12 templates, seed 2027).
  - train_bio.jsonl / val_bio.jsonl: bad 0; train tokens mean 74 / max 118; val mean 81 / max 129 (1 doc > 128).
  - Core counts train: ORG 3516, DATE 3502, PER 2469, LOC 1768, REF 1406, PRODUCT 1339. Val: DATE 1049, ORG 869, PER 635, LOC 465, PRODUCT 434, REF 324.
  - Commit and S3 upload of Days 1-2: [UNVERIFIED] (user reported doing them; output not shown).
- [DONE] Day 3: preprocessing.py (clean with new2old map, remap_spans, pos_tag, preprocess, preprocess_labeled, normalize_date), preprocess_data.py, bio.py refactored (ABBREVIATIONS, add_abbreviations shared with the POS tagger), tests/test_preprocessing.py.
  - train_prep.jsonl: 1,600 docs, dropped 0, bad 0, 118,736 tokens, 27,998 entity tokens (23.6%).
  - val_prep.jsonl: 400 docs, dropped 0, bad 0, 32,497 tokens, 7,657 entity tokens (23.6%).
  - Commit/push of Day 3: [UNVERIFIED].

## 4. Implemented features

- Synthetic generator: 4 doc types x 10 templates, core + extra labels, per-document verify() of offsets, reproducible via seed, train/val template split.
- Format diversity: 8 date formats, 5 REF patterns, 4 currencies, EG/intl phones, emails, 8 street names, footer boilerplate per type.
- Char offsets -> IOB2 conversion and back (bio.py), spaCy blank("en") tokenizer with Ltd./Inc./Corp./Co. special cases (single tokenizer for the project).
- PDF renderer (reportlab) + PDF->PNG (pymupdf) + scan-like degradation (rotation +-1.5 deg, blur, noise, JPEG 55-85).
- Offset-safe preprocessing: HTML tag/entity removal, quote/dash/space normalization (no lowercasing), POS/tag per token, entity remap, date normalization to ISO (post-extraction).

## 5. Files

Created (src/): lists.py, builder.py, formats.py, generator.py, make_data.py, bio.py, inspect_bio.py, export_bio.py, renderer.py, render_samples.py, render_all.py, try_spacy.py, preprocessing.py, preprocess_data.py.
Created (tests/): test_builder.py, test_generator.py, test_bio.py, test_renderer.py, test_preprocessing.py.
Other: reports/annotation_guidelines.md, README.md (minimal), requirements.txt (last frozen in Week 1), .gitignore.
Git-ignored: venv/, .env, data/, mlruns/, mlflow.db, .vscode/, .pytest_cache/, reports/bio_check.txt, **pycache**/.
Local data (not in Git): data/synthetic/{sample,batch1,train,val}.jsonl; data/processed/{batch1_bio,train_bio,val_bio,train_prep,val_prep}.jsonl; data/images/{pdf,scans,samples}, manifest.json. Empty/unused: data/llm, data/raw, data/gold, data/ocr.
Modified in Week 2: generator.py, make_data.py, bio.py, tests/test_generator.py.

## 6. Test results (pytest, observed)

- End of Week 1: 12 passed.
- After invoice split + STREETS fix: 13 passed.
- After email templates: 15 passed.
- After CV + generate_batch split: 17 passed.
- After preprocessing (Week 2 Day 3): 33 passed, 1 warning (fitz FutureWarning).

## 7. Known issues

1. Bedrock: Converse returns `ValidationException: Operation not allowed` for Nova Lite and Claude, in us-east-1 and us-west-2 (Playground and CLI); list-foundation-models works. Support case status unknown. Decision: build without Bedrock.
2. SageMaker quota requests (ml.g4dn.xlarge training + spot) were "Case Opened" on 2026-12-05; not rechecked. Needed in Week 5; Colab GPU is the fallback.
3. fitz FutureWarning: replace `import fitz` with `import pymupdf` in renderer.py (optional, not done).
4. Amounts are not arithmetically consistent and currency can differ inside one document (deferred; document as limitation).
5. Synthetic documents are simpler than real ones; OCR results on them will be optimistic. Validation shares name/company/product lists with train, so it measures template generalization only.
6. DistilBERT subword length exceeds spaCy token length; plan max_length=256 with chunking (Week 5).
7. data/llm folder exists locally but is unused.
8. Resolved during Week 2: STREETS constant deleted by mistake (NameError), merged line in test file (SyntaxError).

## 8. Remaining tasks

Week 2 (planned):

- Day 4-5: gold set, 80-120 docs (30 per type), hand-written or adapted, no personal data, names/companies not copied from lists.py. Core labels on all; extra labels on 10 per type. Annotate in Label Studio per guidelines; export JSON.
- Day 6: Textract: render gold + 100 synthetic docs, DetectDocumentText (sync, single page), save raw JSON, ocr.py (text + word boxes), rapidfuzz alignment for OCR gold, AnalyzeExpense on ~30 invoice pages, 10-15 public samples (check licenses).
- Day 7: final split + dataset statistics (partly covered by generator split), export CoNLL/JSON, commit, then end-of-week S3 upload.
  Weeks 3-6 (planned): baselines + MLflow + classifier; evaluation, error analysis, GLiNER extractor; DistilBERT on SageMaker + comparison; pipeline, Gradio demo, deployment, documentation, cleanup.

## 9. Exact next task

Week 2, Day 4 (user asked to wait before starting):

1. Pre-flight: confirm Day 3 is committed and pushed (`git status`, commit "Week 2 day 3: preprocessing pipeline with POS tagging and tests").
2. Start the gold set: decide the annotation workflow and install Label Studio (method not decided; a separate venv may avoid dependency conflicts).
3. Do NOT upload to S3 until the end of Week 2.

## 10. Working rules

- Code has no comments or docstrings.
- One step at a time, each explained (Egyptian Arabic + English terms), wait for output before continuing.
- Upload to S3 only at the end of each week; never commit data/, .env or access keys.
- Test set (gold) is never used for training or tuning; tune on validation.
- bio.tokenize / shared abbreviations are the only tokenizer rules.
- All tests must pass before commit.

# Current Project State — 2026-12-08
This section supersedes older status notes where they conflict.

## Week 5 — Current Status

### Environment
- Main Python version used for the current setup: Python 3.11.
- `requirements.txt` refreshed using `pip freeze`.
- Previous requirements file preserved as `requirements.txt.bak`.
- `pip check`: no broken requirements found.
- PyTorch installed as CPU build; CUDA is unavailable.

### Automated Tests
- Command: `py -3.11 -m pytest tests -v`
- Result: 47 passed, 0 failed.
- One non-blocking PyMuPDF deprecation warning.

### Model Evaluation
- DistilBERT aug-v2: Clean F1 = 0.7789, OCR F1 = 0.7589.
- GLiNER + Regex: Clean F1 = 0.7698, OCR F1 = 0.7591.
- Hybrid v1: Clean F1 = 0.7388, OCR F1 = 0.7191.
- The evaluated Hybrid pipeline uses DistilBERT aug-v2 + Regex only.
- GLiNER and AnalyzeExpense are not included in Hybrid evaluation scores.

### Dataset Validation
- Train: 1,600 synthetic documents.
- Validation: 400 synthetic documents.
- Test: 80 manually written Gold documents.
- No exact duplicate IDs or identical normalized texts detected across splits.
- The difference in data source and document length may contribute to the validation/test performance gap; this is not proven to be the only cause.
- Keep the test set reserved for final evaluation, not model tuning.

### OCR Error Analysis
- Script: `src/ocr_error_classes.py`
- Documents compared: 80.
- Missing OCR records: 0.
- Total classified differences: 32.
- case_change: 22.
- deleted_character: 4.
- l_vs_1: 4.
- split_word: 1.
- other: 1.
- Results saved to `reports/ocr_error_classes.json`.

### Week 5 Documentation
- Main report: `reports/week5_report.md`.
- Updated Hybrid evaluation scope, dependency notes, comparison-table notes, dataset split caveats, automated test results, and OCR error analysis.
- Remaining work: final consistency check of the report and this project state before declaring Week 5 complete.

