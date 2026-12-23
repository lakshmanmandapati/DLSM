import io

import pymupdf
from PIL import Image

from app.core.config import settings
from app.services import region_detector, vision
from app.services.extractor import DocumentExtractor
from app.services.ocr import OCRResult, OCRService
from app.services.region_detector import Region


def _scanned_pdf(path, count=1):
    image = Image.new("RGB", (600, 800), "white")
    data = io.BytesIO()
    image.save(data, format="PNG")
    with pymupdf.open() as document:
        for _ in range(count):
            page = document.new_page(width=600, height=800)
            page.insert_image(page.rect, stream=data.getvalue())
        document.save(path)


def test_selective_pdf_ocr_and_visual_crop(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "VISION_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "VISION_SCOPE", "diagrams")
    monkeypatch.setattr(settings, "MATH_OCR_ENABLED", True)
    monkeypatch.setattr(settings, "VISION_MAX_REGIONS_PER_PAGE", 1)
    monkeypatch.setattr(settings, "VISION_MAX_IMAGES_PER_DOCUMENT", 1)
    path = tmp_path / "scan.pdf"
    _scanned_pdf(path, 2)
    monkeypatch.setattr(OCRService, "ocr_image_with_layout", lambda _: OCRResult("Invoice text"))
    monkeypatch.setattr(OCRService, "ocr_math_region", lambda _: "x^2")
    page_regions = iter([
        [Region("table", .98, (.05, .1, .95, .9))],
        [Region("chart", .95, (.2, .2, .7, .5)),
         Region("chart", .9, (.1, .6, .4, .8)),
         Region("formula", .93, (.7, .7, .9, .8))],
    ])
    monkeypatch.setattr(region_detector, "detect_regions", lambda _: next(page_regions))
    calls = []

    def describe(data, *, region_type):
        with Image.open(io.BytesIO(data)) as crop:
            calls.append((region_type, crop.size))
        return vision.CaptionResult("A chart.", attempts=1,
                                    usage={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})

    monkeypatch.setattr(vision, "describe_image", describe)
    info = {}
    segments = list(DocumentExtractor.iter_segments(str(path), "pdf", info, layout_aware=True))
    assert len(calls) == 1 and calls[0][0] == "chart"
    assert calls[0][1][0] < 600 * settings.OCR_DPI / 72
    assert info["ocr_pages"] == 2
    assert "[Image description]" not in segments[0].text
    assert "Invoice text" in segments[1].text
    assert "[Image description] A chart." in segments[1].text
    assert "[Formula] x^2" in segments[1].text
    assert info["vision"]["usage"]["total_tokens"] == 120
    assert info["vision"]["pages"][0]["bbox"] == [.2, .2, .7, .5]
    assert info["vision"]["skipped"] == 1
    assert any(block.bbox is not None for block in segments[1].blocks if block.kind == "caption")


def test_generic_images_require_local_diagram_classification(monkeypatch):
    regions = [Region("image", .95, (.1, .1, .4, .4)),
               Region("image", .91, (.6, .1, .9, .4)),
               Region("image", .90, (.1, .6, .4, .9))]
    predictions = iter([("text", .95), ("diagram", .9), ("diagram", .2)])
    monkeypatch.setattr(region_detector, "classify_figure", lambda _: next(predictions))
    with Image.new("RGB", (100, 100)) as image:
        visuals, formulas, text = region_detector.select_regions(image, regions)
    assert len(visuals) == 1 and visuals[0].kind == "diagram"
    assert visuals[0].bbox == regions[1].bbox
    assert not formulas
    assert len(text) == 1 and text[0].kind == "text"


def test_detector_failure_preserves_ocr_and_does_not_call_vision(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "VISION_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "VISION_SCOPE", "diagrams")
    path = tmp_path / "scan.pdf"
    _scanned_pdf(path)
    monkeypatch.setattr(OCRService, "ocr_image_with_layout", lambda _: OCRResult("Invoice text"))

    def unavailable(_):
        raise RuntimeError("Detector unavailable")

    monkeypatch.setattr(region_detector, "detect_regions", unavailable)
    monkeypatch.setattr(vision, "describe_image", lambda *_args, **_kwargs: None)
    info = {}
    segments = list(DocumentExtractor.iter_segments(str(path), "pdf", info))
    assert segments[0].text == "Invoice text"
    assert info["vision"]["status"] == "failed"
    assert info["vision"]["succeeded"] == 0
