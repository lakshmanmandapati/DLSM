#!/usr/bin/env python3
"""Evaluate PDF page-classification decisions on verified benchmark fixtures."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import tempfile
import zlib
from typing import Any

import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter
from pypdf.errors import PdfReadError, PdfStreamError
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
)

from document_agent.ocr.config import OCRConfig
from document_agent.ocr.models import PageAnalysisResult
from document_agent.ocr.analysis import PageAnalyzer
from document_agent.processing.page_extractor import (
    _image_text_is_uncovered,
    _native_text_block_count,
    _page_image_count,
    _page_image_metadata,
    _render_page,
)
from document_agent.processing.pdf_classifier import (
    PDFExtractionMethod,
    PDFPageClassification,
    PDFPageCertainty,
    PDFPageClassifier,
    PDFPageKind,
    PDFPageSignals,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT_ROOT / "benchmarks" / "pdf_classification"
DEFAULT_DATASET = BENCHMARK_ROOT / "dataset.json"
DEFAULT_OUTPUT_DIR = BENCHMARK_ROOT / "results"
BENCHMARK_VERSION = 1
CLASSIFICATIONS = ("NATIVE", "OCR", "SKIP", "FAILURE")
METHOD_TO_CLASSIFICATION = {
    PDFExtractionMethod.NATIVE: "NATIVE",
    PDFExtractionMethod.INTELLIGENT_OCR: "OCR",
    PDFExtractionMethod.SKIP: "SKIP",
    PDFExtractionMethod.FAILURE: "FAILURE",
}
SYNTHETIC_VERIFICATION_STATUS = "synthetic_fixture_verified"
REAL_VERIFICATION_STATUS = "verified"
logger = logging.getLogger(__name__)


class BenchmarkDataError(ValueError):
    """Raised when a classification benchmark dataset is malformed."""


def _add_native_text(writer: PdfWriter, page: Any, text: str) -> None:
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 14 Tf 24 245 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)


def _add_raster_image(
    writer: PdfWriter,
    page: Any,
    image: Image.Image,
    *,
    box: tuple[int, int, int, int] = (0, 0, 300, 300),
) -> None:
    converted = image.convert("RGB")
    try:
        width, height = converted.size
        image_stream = DecodedStreamObject()
        image_stream.set_data(zlib.compress(converted.tobytes()))
        image_stream.update(
            {
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Image"),
                NameObject("/Width"): NumberObject(width),
                NameObject("/Height"): NumberObject(height),
                NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
                NameObject("/BitsPerComponent"): NumberObject(8),
                NameObject("/Filter"): NameObject("/FlateDecode"),
            }
        )
        image_reference = writer._add_object(image_stream)
        resources = page.get("/Resources")
        if not isinstance(resources, DictionaryObject):
            resources = DictionaryObject()
            page[NameObject("/Resources")] = resources
        xobjects = resources.get("/XObject")
        if not isinstance(xobjects, DictionaryObject):
            xobjects = DictionaryObject()
            resources[NameObject("/XObject")] = xobjects
        xobjects[NameObject("/Im0")] = image_reference

        left, bottom, right, top = box
        content = DecodedStreamObject()
        content.set_data(
            (
                f"q {right - left} 0 0 {top - bottom} {left} {bottom} cm "
                "/Im0 Do Q"
            ).encode("ascii")
        )
        previous_content = page.get("/Contents")
        content_reference = writer._add_object(content)
        if previous_content is None:
            page[NameObject("/Contents")] = content_reference
        else:
            page[NameObject("/Contents")] = writer._add_object(
                ArrayObject([previous_content, content_reference])
            )
    finally:
        converted.close()
        image.close()


def _text_image(*, faint: bool = False, sparse: bool = False) -> Image.Image:
    image = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    color = (254, 254, 254) if faint and sparse else (
        (251, 251, 251) if faint else (20, 20, 20)
    )
    lines = ("7",) if sparse else ("SCANNED PAGE", "SECOND LINE", "PAGE TEXT")
    for index, line in enumerate(lines):
        draw.text((22, 90 + index * 34), line, fill=color, font=font)
    return image


def _photo_like_image() -> Image.Image:
    image = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(image)
    for y in range(300):
        shade = 150 + y % 80
        draw.line((0, y, 299, y), fill=(shade, shade, shade))
    for x, y, radius, shade in (
        (70, 90, 45, 80),
        (190, 110, 58, 110),
        (135, 220, 62, 130),
    ):
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(shade, shade, shade),
        )
    return image


def _diagram_image() -> Image.Image:
    image = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 45, 125, 145), outline=(30, 30, 30), width=4)
    draw.ellipse((175, 45, 270, 145), outline=(50, 50, 50), width=4)
    draw.line((125, 95, 175, 95), fill=(20, 20, 20), width=4)
    draw.rectangle((65, 195, 235, 260), outline=(70, 70, 70), width=3)
    return image


def _add_fixture_page(writer: PdfWriter, page: Any, fixture_id: str) -> None:
    if fixture_id == "native_digital":
        _add_native_text(writer, page, "Annual report for the current year")
    elif fixture_id == "short_heading":
        _add_native_text(writer, page, "Annual Report")
    elif fixture_id == "digital_photo":
        _add_native_text(writer, page, "Photograph caption")
        _add_raster_image(
            writer,
            page,
            _photo_like_image(),
            box=(75, 65, 260, 205),
        )
    elif fixture_id == "digital_diagram":
        _add_native_text(writer, page, "Diagram caption")
        _add_raster_image(
            writer,
            page,
            _diagram_image(),
            box=(55, 60, 260, 220),
        )
    elif fixture_id == "scanned_page":
        _add_raster_image(writer, page, _text_image())
    elif fixture_id == "mixed_page":
        _add_native_text(writer, page, "Important Notice")
        _add_raster_image(
            writer,
            page,
            _text_image(),
            box=(0, 0, 300, 220),
        )
    elif fixture_id == "ambiguous_image":
        _add_native_text(writer, page, "Page caption")
        _add_raster_image(
            writer,
            page,
            _text_image(faint=True, sparse=True),
        )
    elif fixture_id == "blank_page":
        return
    elif fixture_id == "faint_scan":
        _add_raster_image(
            writer,
            page,
            _text_image(faint=True),
        )
    else:
        raise BenchmarkDataError(f"Unknown synthetic fixture: {fixture_id}")


def generate_synthetic_pdf(
    fixture_records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    if len(fixture_records) == 1 and fixture_records[0].get("fixture_id") == "corrupt_pdf":
        output_path.write_bytes(b"This is not a valid PDF fixture.")
        return output_path

    ordered = sorted(fixture_records, key=lambda record: record["page_number"])
    page_numbers = [record["page_number"] for record in ordered]
    if page_numbers != list(range(1, len(page_numbers) + 1)):
        raise BenchmarkDataError(
            "Synthetic fixture pages must be numbered consecutively from one."
        )

    writer = PdfWriter()
    writer.add_metadata(
        {
            "/Producer": "PDF Classification Benchmark",
            "/CreationDate": "D:20000101000000Z",
        }
    )
    for record in ordered:
        page = writer.add_blank_page(width=300, height=300)
        _add_fixture_page(writer, page, record["fixture_id"])
    with output_path.open("wb") as pdf_file:
        writer.write(pdf_file)
    return output_path


def _failure_classification(
    signals: PDFPageSignals,
    reason: str,
) -> PDFPageClassification:
    return PDFPageClassification(
        kind=PDFPageKind.UNREADABLE,
        method=PDFExtractionMethod.FAILURE,
        reason_codes=(reason,),
        certainty=PDFPageCertainty.HIGH,
        signals=signals,
    )


def classify_pdf_pages(
    pdf_path: Path,
    page_numbers: set[int],
) -> dict[int, PDFPageClassification]:
    try:
        pdf = PdfReader(pdf_path)
        page_count = len(pdf.pages)
    except (OSError, PdfReadError, PdfStreamError, ValueError, KeyError, TypeError):
        return {
            page_number: _failure_classification(
                PDFPageSignals(native_extraction_failed=True, render_failed=True),
                "document_unreadable",
            )
            for page_number in sorted(page_numbers)
        }
    if page_count == 0:
        return {
            page_number: _failure_classification(
                PDFPageSignals(native_extraction_failed=True, render_failed=True),
                "document_has_no_pages",
            )
            for page_number in sorted(page_numbers)
        }

    classifier = PDFPageClassifier()
    results: dict[int, PDFPageClassification] = {}
    renderer: pdfium.PdfDocument | None = None
    renderer_error: str | None = None
    page_analyzer: PageAnalyzer | None = None
    try:
        for page_number in sorted(page_numbers):
            page_index = page_number - 1
            if page_index >= page_count:
                continue
            page_error = False
            try:
                pdf_page = pdf.pages[page_index]
                native_text = pdf_page.extract_text()
            except (
                PdfReadError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ):
                pdf_page = None
                native_text = None
                page_error = True

            image_count = _page_image_count(pdf_page) if pdf_page is not None else None
            try:
                page_rotation = (
                    int(pdf_page.get("/Rotate", 0) or 0)
                    if pdf_page is not None
                    else None
                )
            except (TypeError, ValueError):
                page_rotation = None
            signals = PDFPageSignals(
                native_text=native_text,
                native_extraction_failed=page_error,
                page_rotation=page_rotation,
                image_count=image_count,
            )

            if signals.native_text_is_credible and image_count == 0:
                results[page_number] = classifier.classify(signals)
                continue

            if renderer is None and renderer_error is None:
                try:
                    renderer = pdfium.PdfDocument(str(pdf_path))
                except (pdfium.PdfiumError, OSError, ValueError) as error:
                    renderer_error = type(error).__name__

            if renderer_error is not None:
                signals = replace(
                    signals,
                    image_text_uncovered=(image_count != 0),
                    render_failed=True,
                )
                results[page_number] = classifier.classify(signals)
                continue

            with ExitStack() as resources:
                try:
                    rendered_page, image = _render_page(
                        renderer,
                        page_index,
                        resources,
                    )
                except (
                    pdfium.PdfiumError,
                    OSError,
                    ValueError,
                    IndexError,
                ):
                    signals = replace(
                        signals,
                        image_text_uncovered=(image_count != 0),
                        render_failed=True,
                    )
                    results[page_number] = classifier.classify(signals)
                    continue

                image_coverage: float | None = None
                native_block_count: int | None = None
                try:
                    pdfium_image_count, image_coverage = _page_image_metadata(
                        rendered_page
                    )
                    image_count = (
                        pdfium_image_count
                        if image_count is None
                        else max(image_count, pdfium_image_count)
                    )
                except (
                    pdfium.PdfiumError,
                    OSError,
                    ValueError,
                    TypeError,
                ) as error:
                    logger.warning(
                        "Image coverage unavailable for benchmark page %d (%s).",
                        page_number,
                        type(error).__name__,
                    )
                try:
                    native_block_count = _native_text_block_count(
                        rendered_page,
                        resources,
                    )
                except (
                    pdfium.PdfiumError,
                    OSError,
                    ValueError,
                    TypeError,
                ) as error:
                    logger.warning(
                        "Native text geometry unavailable for benchmark page "
                        "%d (%s).",
                        page_number,
                        type(error).__name__,
                    )
                if page_analyzer is None:
                    page_analyzer = PageAnalyzer(OCRConfig.from_profile("standard"))
                try:
                    analysis: PageAnalysisResult | None = page_analyzer.analyze(image)
                except (OSError, ValueError) as error:
                    logger.warning(
                        "Visual analysis unavailable for benchmark page %d (%s).",
                        page_number,
                        type(error).__name__,
                    )
                    analysis = None

                signals = replace(
                    signals,
                    image_count=image_count,
                    image_coverage=image_coverage,
                    native_text_block_count=native_block_count,
                    image_text_uncovered=_image_text_is_uncovered(
                        image_count=image_count,
                        native_text_block_count=native_block_count,
                        analysis=analysis,
                    ),
                    visual_analysis=analysis,
                )
                results[page_number] = classifier.classify(signals)
    finally:
        if renderer is not None:
            renderer.close()
    return results


def verify_synthetic_fixture_contract(
    record: dict[str, Any],
    classification: PDFPageClassification,
) -> bool:
    fixture_id = record.get("fixture_id")
    expected_by_fixture = {
        "native_digital": "NATIVE",
        "short_heading": "NATIVE",
        "digital_photo": "NATIVE",
        "digital_diagram": "NATIVE",
        "scanned_page": "OCR",
        "mixed_page": "OCR",
        "ambiguous_image": "OCR",
        "blank_page": "SKIP",
        "faint_scan": "OCR",
        "corrupt_pdf": "FAILURE",
    }
    if (
        fixture_id not in expected_by_fixture
        or record.get("expected_classification") != expected_by_fixture[fixture_id]
    ):
        return False

    signals = classification.signals
    has_native = signals.native_text_is_credible
    has_image = signals.image_count is not None and signals.image_count > 0
    analysis = signals.visual_analysis
    if fixture_id in {"native_digital", "short_heading"}:
        return has_native and signals.image_count == 0
    if fixture_id == "digital_photo":
        return (
            has_native
            and has_image
            and signals.image_text_uncovered is False
        )
    if fixture_id == "digital_diagram":
        return has_native and has_image
    if fixture_id == "scanned_page":
        return (
            not has_native
            and has_image
            and analysis is not None
            and analysis.estimated_line_count >= 2
        )
    if fixture_id == "mixed_page":
        return has_native and has_image and signals.image_text_uncovered is True
    if fixture_id == "ambiguous_image":
        return (
            has_native
            and has_image
            and signals.image_text_uncovered is None
            and analysis is not None
            and analysis.is_blank
            and analysis.luminance_stddev > 0
        )
    if fixture_id == "blank_page":
        return (
            not has_native
            and signals.image_count == 0
            and analysis is not None
            and analysis.is_blank
            and analysis.luminance_stddev == 0
            and analysis.foreground_density == 0
        )
    if fixture_id == "faint_scan":
        return (
            not has_native
            and has_image
            and analysis is not None
            and analysis.luminance_stddev > 0
        )
    return (
        fixture_id == "corrupt_pdf"
        and classification.method is PDFExtractionMethod.FAILURE
    )


def _eligible_record(record: dict[str, Any]) -> tuple[bool, str | None]:
    expected = record.get("expected_classification")
    status = record.get("reference_verification_status")
    source_type = record.get("source_type")
    if expected not in CLASSIFICATIONS:
        return False, "missing_or_invalid_expected_classification"
    if source_type == "synthetic":
        if status != SYNTHETIC_VERIFICATION_STATUS:
            return False, "unverified_synthetic_fixture_label"
    elif source_type == "real_pdf":
        if status != REAL_VERIFICATION_STATUS:
            return False, "unverified_reference"
    else:
        return False, "unsupported_source_type"
    return True, None


def calculate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    matrix = {
        expected: {actual: 0 for actual in CLASSIFICATIONS}
        for expected in CLASSIFICATIONS
    }
    for record in records:
        expected = record["expected_classification"]
        actual = record["actual_classification"]
        matrix[expected][actual] += 1

    per_class: dict[str, dict[str, int | float | None]] = {}
    for class_name in CLASSIFICATIONS:
        true_positive = matrix[class_name][class_name]
        support = sum(matrix[class_name].values())
        predicted = sum(matrix[expected][class_name] for expected in CLASSIFICATIONS)
        precision = true_positive / predicted if predicted else None
        recall = true_positive / support if support else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None
            and recall is not None
            and precision + recall
            else 0.0
            if precision is not None and recall is not None
            else None
        )
        per_class[class_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    count = len(records)
    correct = sum(matrix[class_name][class_name] for class_name in CLASSIFICATIONS)
    expected_ocr = [
        row for row in records if row["expected_classification"] == "OCR"
    ]
    expected_native = [
        row for row in records if row["expected_classification"] == "NATIVE"
    ]
    expected_blank = [
        row for row in records if row["expected_classification"] == "SKIP"
    ]
    expected_nonblank = [
        row for row in records if row["expected_classification"] != "SKIP"
    ]
    blank_correct = sum(
        row["actual_classification"] == "SKIP" for row in expected_blank
    )
    nonblank_preserved = sum(
        row["actual_classification"] != "SKIP" for row in expected_nonblank
    )
    return {
        "evaluated_pages": count,
        "correct_pages": correct,
        "overall_accuracy": correct / count if count else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "false_native_rate": (
            sum(row["actual_classification"] == "NATIVE" for row in expected_ocr)
            / len(expected_ocr)
            if expected_ocr
            else None
        ),
        "unnecessary_ocr_rate": (
            sum(row["actual_classification"] == "OCR" for row in expected_native)
            / len(expected_native)
            if expected_native
            else None
        ),
        "blank_page_accuracy": (
            (blank_correct + nonblank_preserved) / count if count else None
        ),
        "blank_skip_recall": (
            blank_correct / len(expected_blank) if expected_blank else None
        ),
        "content_preservation_rate": (
            nonblank_preserved / len(expected_nonblank)
            if expected_nonblank
            else None
        ),
        "ocr_usage_rate": (
            sum(row["actual_classification"] == "OCR" for row in records) / count
            if count
            else None
        ),
    }


def _format_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def _signal_snapshot(signals: PDFPageSignals) -> dict[str, Any]:
    analysis = signals.visual_analysis
    return {
        "native_text_available": signals.has_native_text,
        "native_text_credible": signals.native_text_is_credible,
        "character_count": signals.character_count,
        "word_count": signals.word_count,
        "replacement_character_count": signals.replacement_character_count,
        "native_text_block_count": signals.native_text_block_count,
        "native_text_coverage": signals.native_text_coverage,
        "image_count": signals.image_count,
        "image_coverage": signals.image_coverage,
        "image_text_uncovered": signals.image_text_uncovered,
        "page_rotation": signals.page_rotation,
        "native_extraction_failed": signals.native_extraction_failed,
        "render_failed": signals.render_failed,
        "visual_analysis": (
            None
            if analysis is None
            else {
                "is_blank": analysis.is_blank,
                "luminance_stddev": analysis.luminance_stddev,
                "foreground_density": analysis.foreground_density,
                "estimated_line_count": analysis.estimated_line_count,
            }
        ),
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    summary = result["metrics"]
    lines = [
        "# PDF Page Classification Benchmark",
        "",
        f"- Dataset: `{result['dataset_id']}`",
        f"- Dataset SHA-256: `{result['dataset_sha256']}`",
        f"- Evaluated pages: {summary['evaluated_pages']}",
        f"- Synthetic pages: {result['synthetic_pages']}",
        f"- Real PDF pages: {result['real_pdf_pages']}",
        f"- Excluded records: {len(result['excluded_records'])}",
        "",
        "## Overall metrics",
        "",
        f"- Accuracy: {_format_rate(summary['overall_accuracy'])}",
        f"- False-native rate (expected OCR predicted NATIVE): "
        f"{_format_rate(summary['false_native_rate'])}",
        f"- Unnecessary OCR rate (expected NATIVE predicted OCR): "
        f"{_format_rate(summary['unnecessary_ocr_rate'])}",
        f"- Blank-page binary accuracy: {_format_rate(summary['blank_page_accuracy'])}",
        f"- Blank skip recall: {_format_rate(summary['blank_skip_recall'])}",
        f"- Content preservation rate: "
        f"{_format_rate(summary['content_preservation_rate'])}",
        f"- OCR usage rate: {_format_rate(summary['ocr_usage_rate'])}",
        "",
        "## Per-class metrics",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for class_name in CLASSIFICATIONS:
        metrics = summary["per_class"][class_name]
        lines.append(
            f"| {class_name} | {_format_rate(metrics['precision'])} | "
            f"{_format_rate(metrics['recall'])} | {_format_rate(metrics['f1'])} | "
            f"{metrics['support']} |"
        )
    lines.extend(
        [
            "",
            "## Confusion matrix",
            "",
            "| Expected \\\\ Actual | " + " | ".join(CLASSIFICATIONS) + " |",
            "|---|" + "---:|" * len(CLASSIFICATIONS),
        ]
    )
    for expected in CLASSIFICATIONS:
        counts = summary["confusion_matrix"][expected]
        lines.append(
            f"| {expected} | "
            + " | ".join(str(counts[actual]) for actual in CLASSIFICATIONS)
            + " |"
        )
    lines.extend(
        [
            "",
            "## Page predictions",
            "",
            "| Document | Type | Page | Expected | Actual | Method | Certainty | Reference status | Correct |",
            "|---|---|---:|---|---|---|---|---|---:|",
        ]
    )
    for row in result["records"]:
        lines.append(
        f"| {row['document_id']} | {row['source_type']} | {row['page_number']} | "
            f"{row['expected_classification']} | {row['actual_classification']} | "
            f"{row['selected_extraction_method']} | {row['certainty']} | "
            f"{row['reference_verification_status']} | {row['correct']} |"
        )
    lines.extend(["", "## Exclusions", ""])
    if result["excluded_records"]:
        for record in result["excluded_records"]:
            lines.append(
                f"- {record['document_id']} page {record['page_number']}: "
                f"{record['exclusion_reason']} "
                f"(reference status: {record['reference_verification_status']})"
            )
    else:
        lines.append("- None.")
    lines.append("")
    lines.append(
        "Synthetic fixtures and any verified real-PDF records are reported "
        "separately; this benchmark does not run OCR or score WER/CER."
    )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    dataset_path: Path = DEFAULT_DATASET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    allow_real_pdfs: bool = False,
) -> dict[str, Any]:
    try:
        raw_dataset = dataset_path.read_bytes()
        dataset = json.loads(raw_dataset)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BenchmarkDataError(
            f"Could not read dataset ({type(error).__name__})."
        ) from error
    if not isinstance(dataset, dict) or not isinstance(dataset.get("pages"), list):
        raise BenchmarkDataError("Dataset must contain a pages array.")

    records = dataset["pages"]
    for record in records:
        if not isinstance(record, dict):
            raise BenchmarkDataError("Every dataset page must be an object.")
        if (
            not isinstance(record.get("document_id"), str)
            or not record["document_id"].strip()
            or isinstance(record.get("page_number"), bool)
            or not isinstance(record.get("page_number"), int)
            or record["page_number"] < 1
        ):
            raise BenchmarkDataError("Each page requires a document ID and positive page number.")

    duplicate_keys: set[tuple[str, int]] = set()
    for record in records:
        key = (record["document_id"], record["page_number"])
        if key in duplicate_keys:
            raise BenchmarkDataError(f"Duplicate document/page entry: {key}.")
        duplicate_keys.add(key)

    excluded_records: list[dict[str, Any]] = []
    eligible_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        eligible, reason = _eligible_record(record)
        if not eligible:
            excluded_records.append(
                {
                    **record,
                    "exclusion_reason": reason,
                }
            )
        elif record["source_type"] == "real_pdf" and not allow_real_pdfs:
            excluded_records.append(
                {**record, "exclusion_reason": "real_pdf_processing_disabled"}
            )
        else:
            eligible_by_document[record["document_id"]].append(record)

    evaluated_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="pdf-classification-benchmark-") as temp:
        temp_dir = Path(temp)
        synthetic_records_by_document: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            if (
                record.get("source_type") == "synthetic"
                and record["document_id"] in eligible_by_document
            ):
                synthetic_records_by_document[record["document_id"]].append(record)
        synthetic_paths: dict[str, Path] = {}
        for document_id, document_records in synthetic_records_by_document.items():
            filename = hashlib.sha256(document_id.encode("utf-8")).hexdigest()
            path = temp_dir / f"{filename}.pdf"
            synthetic_paths[document_id] = generate_synthetic_pdf(
                document_records,
                path,
            )

        for document_id, document_records in eligible_by_document.items():
            source_type = document_records[0]["source_type"]
            if source_type == "synthetic":
                pdf_path = synthetic_paths[document_id]
            else:
                source_pdf = document_records[0].get("source_pdf")
                if not isinstance(source_pdf, str):
                    for record in document_records:
                        excluded_records.append(
                            {
                                **record,
                                "exclusion_reason": "missing_source_pdf_path",
                            }
                        )
                    continue
                pdf_path = (PROJECT_ROOT / source_pdf).resolve()
                try:
                    pdf_path.relative_to((BENCHMARK_ROOT / "pdfs").resolve())
                except ValueError:
                    for record in document_records:
                        excluded_records.append(
                            {
                                **record,
                                "exclusion_reason": "source_pdf_outside_benchmark_pdfs",
                            }
                        )
                    continue
                if not pdf_path.is_file():
                    for record in document_records:
                        excluded_records.append(
                            {**record, "exclusion_reason": "missing_source_pdf"}
                        )
                    continue

            classifications = classify_pdf_pages(
                pdf_path,
                {record["page_number"] for record in document_records},
            )
            for record in document_records:
                classification = classifications.get(record["page_number"])
                if classification is None:
                    excluded_records.append(
                        {**record, "exclusion_reason": "missing_page_in_pdf"}
                    )
                    continue
                if source_type == "synthetic" and not verify_synthetic_fixture_contract(
                    record,
                    classification,
                ):
                    excluded_records.append(
                        {
                            **record,
                            "exclusion_reason": "synthetic_fixture_contract_failed",
                        }
                    )
                    continue
                actual = METHOD_TO_CLASSIFICATION[classification.method]
                evaluated_rows.append(
                    {
                        "document_id": document_id,
                        "page_number": record["page_number"],
                        "source_type": source_type,
                        "fixture_id": record.get("fixture_id"),
                        "expected_classification": record[
                            "expected_classification"
                        ],
                        "actual_classification": actual,
                        "classifier_page_kind": classification.kind.value,
                        "selected_extraction_method": classification.method.value,
                        "certainty": classification.certainty.value,
                        "reason_codes": list(classification.reason_codes),
                        "signals": _signal_snapshot(classification.signals),
                        "correct": actual == record["expected_classification"],
                        "reference_verification_status": record[
                            "reference_verification_status"
                        ],
                        "label_basis": record.get("label_basis"),
                        "fixture_contract_verified": (
                            source_type == "synthetic"
                        ),
                    }
                )

    metrics = calculate_metrics(evaluated_rows)
    result = {
        "benchmark_version": BENCHMARK_VERSION,
        "dataset_id": dataset.get("dataset_id", dataset_path.stem),
        "dataset_version": dataset.get("dataset_version"),
        "dataset_sha256": hashlib.sha256(raw_dataset).hexdigest(),
        "evaluation_type": "pdf_page_classification",
        "configuration": {
            "render_scale": 2,
            "page_analyzer_profile": "standard",
            "ocr_executed": False,
            "wer_cer_scored": False,
        },
        "runtime_dependencies": {
            "pypdf": importlib.metadata.version("pypdf"),
            "pypdfium2": importlib.metadata.version("pypdfium2"),
            "Pillow": importlib.metadata.version("Pillow"),
        },
        "synthetic_pages": sum(
            row["source_type"] == "synthetic" for row in evaluated_rows
        ),
        "real_pdf_pages": sum(
            row["source_type"] == "real_pdf" for row in evaluated_rows
        ),
        "document_count": len(
            {row["document_id"] for row in evaluated_rows}
        ),
        "reference_verification_statuses": dict(
            sorted(
                Counter(
                    row["reference_verification_status"]
                    for row in evaluated_rows
                ).items()
            )
        ),
        "metrics": metrics,
        "records": evaluated_rows,
        "excluded_records": excluded_records,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "classification_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "classification_report.md").write_text(
        render_markdown_report(result),
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate PDF page routing without running OCR or WER/CER."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--allow-real-pdfs",
        action="store_true",
        help="Permit verified real PDFs under benchmarks/pdf_classification/pdfs.",
    )
    args = parser.parse_args(argv)
    try:
        result = run_benchmark(
            args.dataset,
            args.output_dir,
            allow_real_pdfs=args.allow_real_pdfs,
        )
    except BenchmarkDataError as error:
        parser.error(str(error))
    print(
        f"Evaluated {result['metrics']['evaluated_pages']} pages; "
        f"accuracy={_format_rate(result['metrics']['overall_accuracy'])}; "
        f"excluded={len(result['excluded_records'])}."
    )
    print(f"Results: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
