Week 4: Evaluation, Error Analysis, and Zero-Shot Extractor

1\. Evaluation setup



All results use the gold test set: 80 hand-labeled documents, 20 per document type (invoice, purchase order, email, CV). The test set was never used for training or tuning. Scoring uses seqeval in strict mode with the IOB2 tagging scheme. An entity counts as correct only when its label and exact span both match. Scores are reported per label, as micro averages (all labels pooled) and macro averages (each label weighted equally).



Two inputs were tested: clean text (the synthetic document text) and OCR text (the text Amazon Textract extracted from rendered images of the same documents).



2\. Results on clean text



The CRF (conditional random field) model reached a micro F1 of 0.65 and a macro F1 of 0.65.



Label	F1

DATE	0.81

LOC	0.71

ORG	0.29

PER	0.59

PRODUCT	0.64

REF	0.88



REF and DATE are strongest, because they follow regular formats. ORG is the weakest label, and the error analysis explains why (section 4).



3\. Effect of OCR



Scanning reduces the CRF's micro F1 from 0.65 to 0.62. The drop is uneven. PRODUCT falls from 0.64 to 0.34, because product names with model numbers and symbols are often split or garbled by OCR. DATE, LOC, and REF fall only slightly. ORG and PER barely change. Eleven gold entities could not be located in the OCR text, so they were excluded from the OCR answer key. This makes the OCR score slightly generous, and it should be read with that in mind.



4\. Error analysis



The CRF made 234 errors on the clean test set, and 355 entities were correct. The errors fall into four types:



Type confusion (111): the right span is found but the wrong label is assigned.

Missed (54): real entities not found.

Boundary (37): the right label on a span that is too short or too long.

False alarm (32): entities predicted where none exist.



The largest single pattern is organizations labeled as people (74 cases). Company names that start with two capitalized words, such as "Al Amal Medical Supplies," are often cut to "Al Amal" and labeled PER. This also accounts for most of the false PER alarms, which explains PER's high recall (0.97) but low precision (0.42). Boundary errors usually drop the final word of a multi-word name, such as "Packaging LLC" for "Nile Delta Packaging LLC."



5\. Zero-shot extractor (GLiNER)



The zero-shot track used GLiNER (gliner\_small-v2.1), which finds entities from label names given at run time, without task-specific training. Label wordings and confidence thresholds were chosen on 100 validation invoices only. The chosen settings were:



Label	Wording	Threshold

DATE	date	0.2

LOC	location	0.4

ORG	organization	0.2

PER	person name	0.2

PRODUCT	product name	0.2

REF	invoice number	0.4



On the test set, the zero-shot extractor reached a micro F1 of 0.77 and a macro F1 of 0.71, compared with 0.65 for the CRF on the same documents. By label, zero-shot is better on DATE (0.84 vs 0.81), LOC (0.74 vs 0.71), ORG (0.82 vs 0.29), and PER (0.92 vs 0.59). The CRF is better on PRODUCT (0.64 vs 0.30) and REF (0.88 vs 0.64).



By document type, zero-shot scored 0.85 on invoices, the type it was tuned on, and between 0.71 and 0.80 on the others.



6\. Limitations

Small test set. 80 documents means differences of a few points may be noise.

Tuning on invoices only. The wordings and thresholds were chosen on invoice validation data. Scores on other document types are not tuned and should be read as a lower bound on what tuning could achieve.

Validation and test gap for PRODUCT. Zero-shot PRODUCT scored 0.87 on validation invoices and 0.30 on the test set. The product wording appears to fit the invoice layouts used for tuning and not carry over to other formats.

Synthetic data. The documents are generated from templates, so they are cleaner than real scans, and OCR results are likely optimistic.

Model retraining. The original CRF model file could not reproduce its reported validation score, so it was retrained on the current data. The test score is 0.65 after retraining, compared with 0.70 in the earlier Week 3 table. The retrained result is the one reported here.

7\. Summary



The zero-shot extractor outperforms the CRF overall, mainly because it handles organization and person names much better. The CRF remains stronger for product names and reference numbers. A hybrid system that uses each method where it is strongest is the natural next step, but the hybrid choice should be made on validation data before it is tested.

