Week 4: Evaluation, Error Analysis, and Zero-Shot Extractor

1\. Evaluation setup



All results use the gold test set: 80 hand-labeled documents, 20 per document type (invoice, purchase order, email, CV). The test set was never used for training or tuning. Scoring uses seqeval in strict mode with the IOB2 tagging scheme. An entity counts as correct only when its label and exact span both match. Scores are reported as micro averages (all labels pooled) and macro averages (each label weighted equally).



Two inputs were tested: clean text (the synthetic document text) and OCR text (the text Amazon Textract extracted from rendered images of the same documents). For OCR, the answer key is built from the text Textract actually produced for each gold entity. Eleven gold entities could not be located in the OCR text and are excluded from the key, so the OCR scores are slightly generous. The same answer key is used for every model, so the OCR results are directly comparable.



2\. Overall results

Model	Clean micro F1	OCR micro F1	Change

Rules (regex patterns)	0.22	0.22	none

spaCy (en\_core\_web\_md)	0.40	0.40	none

Amazon Comprehend	0.68	0.66	-0.02

CRF (trained on our data)	0.65	0.62	-0.03

Zero-shot (GLiNER)	0.77	0.76	-0.01



The zero-shot extractor is the strongest model on both clean and OCR text. Comprehend is second.OCR costs the CRF the most on product names (0.64 to 0.34). The cause has not been verified., but the effect differs by label (section 3).



3\. Per-label results



CRF (clean / OCR F1): DATE 0.81 / 0.79, LOC 0.71 / 0.70, ORG 0.29 / 0.30, PER 0.59 / 0.60, PRODUCT 0.64 / 0.34, REF 0.88 / 0.86.



Zero-shot GLiNER (clean / OCR F1): DATE 0.83 / 0.80, LOC 0.74 / 0.74, ORG 0.81 / 0.81, PER 0.91 / 0.90, PRODUCT 0.27 / 0.22, REF 0.62 / 0.61.



Comprehend's REF misses have not been traced to a cause yet.

Rules and spaCy: Rules find only DATE and REF, so the other labels score zero. spaCy's labels were mapped to ours, which leaves PRODUCT near zero.



Patterns across models:



ORG is the hardest label for the CRF (0.29), but the zero-shot model (0.81) and Comprehend (0.63) handle it well. The CRF confuses companies with people (section 4).

PRODUCT is the hardest label overall. OCR damage is largest here: the CRF drops from 0.64 to 0.34, because product names with model numbers and symbols are split or garbled by scanning.

REF scores well with the CRF and zero-shot, but Rules and Comprehend find only about a quarter of reference numbers, because their patterns don't cover the formats used in our documents.

DATE, LOC, and PER hold up under OCR for every model that finds them.

4\. CRF error analysis (clean text)



The CRF made 234 errors on the clean test set, and 355 entities were correct. The errors fall into four types:



Type confusion (111): the right span is found but the wrong label is assigned.

Missed (54): real entities not found.

Boundary (37): the right label on a span that is too short or too long.

False alarm (32): entities predicted where none exist.



The largest single pattern is organizations labeled as people (74 cases). Company names that start with two capitalized words, such as "Al Amal Medical Supplies," are often cut to "Al Amal" and labeled PER. This also explains most false PER alarms, and why PER has high recall (0.97) but low precision (0.42). Boundary errors usually drop the final word of a multi-word name, such as "Packaging LLC" for "Nile Delta Packaging LLC."



5\. Zero-shot extractor (GLiNER)



The zero-shot extractor uses GLiNER (gliner\_small-v2.1), which finds entities from label names given at run time, without task-specific training. Label wordings and confidence thresholds were chosen on 100 validation invoices only:



Label	Wording	Threshold

DATE	date	0.2

LOC	location	0.4

ORG	organization	0.2

PER	person name	0.2

PRODUCT	product name	0.2

REF	invoice number	0.4



Purchase orders, emails, and CVs use the same label set with type-specific wordings for REF ("order number" for purchase orders, "reference number" for emails) and no REF label for CVs. These wordings were not tuned on validation.



Validator Regex validators for email addresses, phone numbers, and currency values were also tested. None of the zero-shot labels is one of these types, so they rejected 0 of 577 entities. Their logic was checked on sample strings, but they had no effect on the test results... Each extracted entity must match text found in the source document. On clean text, all 577 proposed entities passed. On OCR text, all 575 passed. The validator therefore confirms that the outputs are grounded in the document, but it rejected nothing, because GLiNER reads the same text it is checked against. Its value would show more clearly if the extractor read from a different source.



By document type: zero-shot micro F1 was 0.85 on invoices (the type tuned on), and between 0.71 and 0.80 on the others.



Ablation. The CRF was retrained on 25%, 50%, and 100% of the training data, and on 3 versus 7 templates per document type. Validation F1 rose from 0.91 at 25% (400 rows) to 0.93 at 100% (1600 rows). Using 3 templates per type dropped validation F1 to 0.83, against 0.93 with 7. Template variety mattered more than data volume.



Confusion matrix. The CRF's largest off-diagonal cell on the test set is ORG labeled as PER (165 tokens). This matches the type-confusion finding in section 4.



Error taxonomy on OCR text. Each model's errors were sorted into boundary, type confusion, missed, and spurious, against 547 gold spans. Correct spans: zero-shot 416, Comprehend 367, CRF 333, spaCy 204, rules 78. Zero-shot has the fewest total errors (197). Rules misses most entities because its patterns cover only DATE and REF.



OCR character check. Across the 80 OCR test documents, only 10 character-level differences from the clean text were found. Most are pipe characters (|) read as "i" or dropped, plus two hyphen-spacing errors. None are O/0 or l/1 confusions. OCR damage is small at the character level, so the larger score drops on OCR text are not explained by character errors. The cause is still unverified and needs a token-alignment check.



Documentation. GLiNER (gliner\_small-v2.1): Apache-2.0 license, 152.6 million parameters. spaCy en\_core\_web\_md: 56.5 MB on disk. CRF: 0.18 MB. Runtime for 80 OCR documents, prediction only: rules 0.0 s, CRF 0.02 s, spaCy 0.53 s, zero-shot 6.2 s. Comprehend was not timed because its responses were cached. All timings come from one Windows 11 machine with an Intel CPU.

6\. Limitations

Small test set. 80 documents, so differences of a few points may be noise.

Tuning on invoices only. Wordings and thresholds were chosen on invoice validation data. Scores on other document types are not tuned.

PRODUCT gap. Zero-shot PRODUCT scored 0.87 on validation invoices and 0.27 on the test set. The wording appears to fit the invoice layouts used for tuning, not the other formats.

Synthetic data. Documents are generated from templates, so they are cleaner than real scans, and OCR results are likely optimistic.

CRF retraining. The saved CRF file could not reproduce its reported validation score, so it was retrained on the current data. Its test score is 0.65, compared with 0.70 in the earlier Week 3 table. The retrained result is the one reported here.

Comprehend. We used the general-purpose entity detection service, not a custom model, and it has no product wording tuned to our labels.

AnalyzeExpense (Textract's invoice API) was not run on invoices, because it requires AWS access that was not available. The comparison with GLiNER on invoices is therefore not included. Ablation (training on less data and fewer templates) and OCR error classification were planned but not completed.

7\. Summary



The zero-shot extractor is the strongest model on both clean and OCR text, mainly because it handles organization and person names well. Comprehend is a close second and has the best ORG score among the baselines. The CRF remains competitive for REF but is weak on ORG. Scanning costs the CRF the most on product names. Product names are the main weakness of every model, and that should be the focus of future work. A hybrid system that uses each model where it is strongest is the natural next step, but the hybrid choice should be made on validation data before it is tested.

