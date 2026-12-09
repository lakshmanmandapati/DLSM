# Reusing the OCR components

The OCR implementation is organized as a small package under
`document_agent/ocr/`:

- `config` defines immutable profiles and validated settings.
- `preprocessing` contains Pillow image transformations.
- `analysis` estimates page quality and layout.
- `recognizer` adapts Tesseract output into typed results.
- `engine` coordinates those components, quality checks, and retries.
- `models` defines shared result and error types.

New code should import from `document_agent.ocr`:

```python
from document_agent.ocr import IntelligentOCREngine, OCRConfig

engine = IntelligentOCREngine(OCRConfig.from_profile("standard"))
result = engine.process(image)
print(result.recognition.text)
```

Individual components can also be used independently:

```python
from document_agent.ocr import ImagePreprocessor, OCRConfig

preprocessor = ImagePreprocessor(OCRConfig())
prepared_image = preprocessor.preprocess(image)
```

The existing `document_agent.ocr_engine` import remains available for current
callers. New projects can reuse the `document_agent/ocr` package and need Pillow,
`pytesseract`, and a Tesseract installation with the requested language data.
This repository does not yet publish the OCR package as a separate installable
distribution.

## PDF page extraction

PDF pages are classified independently by `document_agent.processing.pdf_classifier`.
Native pages use their embedded text; scanned, mixed, and ambiguous pages use the
OCR route; confidently blank pages are skipped; pages that cannot be rendered or
read are reported as unreadable. Native text is not merged into OCR output.

The existing `intelligent_ocr_enabled` option is preserved: it selects the
intelligent OCR engine for OCR-routed pages when enabled, and the legacy Tesseract
fallback otherwise. The existing page/API contract has no blank status, so a
skipped blank page is represented with status `extracted` and `extracted_text=None`;
consumers cannot distinguish it from another non-error page with no text.
