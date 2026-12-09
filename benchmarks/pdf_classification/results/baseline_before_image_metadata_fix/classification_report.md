# PDF Page Classification Benchmark

- Dataset: `pdf-page-classification-synthetic`
- Dataset SHA-256: `94e5cae4c98c336bc686bcc45fee6d60a136b68cd6b736e2174e9f4c7654c705`
- Evaluated pages: 13
- Synthetic pages: 13
- Real PDF pages: 0
- Excluded records: 0

## Overall metrics

- Accuracy: 0.9231
- False-native rate (expected OCR predicted NATIVE): 0.0000
- Unnecessary OCR rate (expected NATIVE predicted OCR): 0.2000
- Blank-page binary accuracy: 1.0000
- Blank skip recall: 1.0000
- Content preservation rate: 1.0000
- OCR usage rate: 0.4615

## Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| NATIVE | 1.0000 | 0.8000 | 0.8889 | 5 |
| OCR | 0.8333 | 1.0000 | 0.9091 | 5 |
| SKIP | 1.0000 | 1.0000 | 1.0000 | 2 |
| FAILURE | 1.0000 | 1.0000 | 1.0000 | 1 |

## Confusion matrix

| Expected \\ Actual | NATIVE | OCR | SKIP | FAILURE |
|---|---:|---:|---:|---:|
| NATIVE | 4 | 1 | 0 | 0 |
| OCR | 0 | 5 | 0 | 0 |
| SKIP | 0 | 0 | 2 | 0 |
| FAILURE | 0 | 0 | 0 | 1 |

## Page predictions

| Document | Type | Page | Expected | Actual | Method | Certainty | Reference status | Correct |
|---|---|---:|---|---|---|---|---|---:|
| native-digital | synthetic | 1 | NATIVE | NATIVE | native | high | synthetic_fixture_verified | True |
| short-heading | synthetic | 1 | NATIVE | NATIVE | native | high | synthetic_fixture_verified | True |
| digital-photo | synthetic | 1 | NATIVE | NATIVE | native | high | synthetic_fixture_verified | True |
| digital-diagram | synthetic | 1 | NATIVE | OCR | intelligent_ocr | high | synthetic_fixture_verified | False |
| scanned-page | synthetic | 1 | OCR | OCR | intelligent_ocr | high | synthetic_fixture_verified | True |
| mixed-page | synthetic | 1 | OCR | OCR | intelligent_ocr | high | synthetic_fixture_verified | True |
| ambiguous-image | synthetic | 1 | OCR | OCR | intelligent_ocr | low | synthetic_fixture_verified | True |
| blank-page | synthetic | 1 | SKIP | SKIP | skip | high | synthetic_fixture_verified | True |
| faint-scan | synthetic | 1 | OCR | OCR | intelligent_ocr | high | synthetic_fixture_verified | True |
| mixed-multipage | synthetic | 1 | NATIVE | NATIVE | native | high | synthetic_fixture_verified | True |
| mixed-multipage | synthetic | 2 | OCR | OCR | intelligent_ocr | high | synthetic_fixture_verified | True |
| mixed-multipage | synthetic | 3 | SKIP | SKIP | skip | high | synthetic_fixture_verified | True |
| unreadable-document | synthetic | 1 | FAILURE | FAILURE | failure | high | synthetic_fixture_verified | True |

## Exclusions

- None.

Synthetic fixtures and any verified real-PDF records are reported separately; this benchmark does not run OCR or score WER/CER.
