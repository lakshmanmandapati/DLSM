#!/usr/bin/env python3
"""Benchmark installed and downloaded Tesseract OCR configurations on PDFs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import re
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import unicodedata
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageDraw

from document_agent.ocr_engine import ImagePreprocessor, MAX_DESKEW_WIDTH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = PROJECT_ROOT / "data" / "ocr_benchmark"
MODEL_SOURCES = {
    "tessdata_fast": (
        "https://raw.githubusercontent.com/tesseract-ocr/"
        "tessdata_fast/main/eng.traineddata"
    ),
    "tessdata_best": (
        "https://raw.githubusercontent.com/tesseract-ocr/"
        "tessdata_best/main/eng.traineddata"
    ),
}
RENDER_DPI = (144, 300)
PSM_VALUES = (3, 4, 6)
PREPROCESSING = ("original", "grayscale", "threshold", "deskew")
CONTROLLED_PREPROCESSING = ("original", "threshold")
EXPERIMENT_PREPROCESSING = {
    "B": "grayscale",
    "C": "threshold",
    "D": "denoise_threshold",
    "E": "threshold_deskew",
}
PREPROCESSING_DESCRIPTIONS = {
    "original": "original image (no preprocessing)",
    "grayscale": "grayscale",
    "threshold": "grayscale + Otsu threshold",
    "denoise_threshold": "grayscale + 3x3 median denoising + Otsu",
    "threshold_deskew": "grayscale + Otsu + deskew",
}
EXPERIMENT_PSMS = {"F": 4, "G": 6, "H": 11}
OCR_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ModelConfig:
    name: str
    tessdata_dir: Path | None
    oem: int | None


@dataclass(frozen=True)
class ExperimentConfig:
    experiment: str
    model: str
    oem: int | None
    psm: int | None
    dpi: int
    preprocessing: str


@dataclass(frozen=True)
class BenchmarkConfiguration:
    model: ModelConfig
    dpi: int
    psm: int | None
    preprocessing: str
    experiment: str | None = None


def build_experiment_configurations(
    best_preprocessing: str | None = None,
) -> list[ExperimentConfig]:
    configurations = [
        ExperimentConfig("A", "installed-default", None, None, 144, "original"),
        *(
            ExperimentConfig(
                experiment,
                "installed-eng-oem1",
                1,
                3,
                144,
                preprocessing,
            )
            for experiment, preprocessing in EXPERIMENT_PREPROCESSING.items()
        ),
    ]
    if best_preprocessing is None:
        return configurations
    if best_preprocessing not in EXPERIMENT_PREPROCESSING.values():
        raise ValueError(f"Unknown experiment preprocessing: {best_preprocessing}")
    configurations.extend(
        ExperimentConfig(
            experiment,
            "installed-eng-oem1",
            1,
            psm,
            144,
            best_preprocessing,
        )
        for experiment, psm in EXPERIMENT_PSMS.items()
    )
    return configurations


def parse_pages(value: str) -> list[int]:
    try:
        pages = [int(item.strip()) for item in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Pages must be comma-separated positive integers."
        ) from error
    if not pages or any(page < 1 for page in pages):
        raise argparse.ArgumentTypeError(
            "Pages must be comma-separated positive integers."
        )
    return list(dict.fromkeys(pages))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def installed_tesseract_info() -> dict[str, Any]:
    version_result = subprocess.run(
        ["tesseract", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    languages_result = subprocess.run(
        ["tesseract", "--list-langs"],
        check=True,
        capture_output=True,
        text=True,
    )
    version = version_result.stdout.splitlines()[0].strip()
    language_output = languages_result.stdout + languages_result.stderr
    directory_match = re.search(r'in "([^"]+)"', language_output)
    tessdata_dir = Path(directory_match.group(1)) if directory_match else None
    languages = [
        line.strip()
        for line in language_output.splitlines()
        if re.fullmatch(r"[A-Za-z0-9_]+", line.strip())
    ]
    traineddata = (
        tessdata_dir / "eng.traineddata"
        if tessdata_dir is not None
        else None
    )
    return {
        "version": version,
        "tessdata_dir": str(tessdata_dir) if tessdata_dir else None,
        "languages": languages,
        "eng_traineddata": (
            {
                "size_bytes": traineddata.stat().st_size,
                "sha256": sha256_file(traineddata),
            }
            if traineddata is not None and traineddata.is_file()
            else None
        ),
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def download_model(name: str, url: str, target: Path) -> dict[str, Any]:
    if urlparse(url).hostname != "raw.githubusercontent.com":
        raise ValueError("Model downloads must use the official GitHub host.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.stat().st_size < 1024:
        temporary = target.with_suffix(".traineddata.part")
        try:
            request = Request(url, headers={"User-Agent": "ocr-benchmark"})
            with urlopen(request, timeout=90) as response, temporary.open("wb") as file:
                while chunk := response.read(1024 * 1024):
                    file.write(chunk)
            if temporary.stat().st_size < 1024:
                raise ValueError("Downloaded trained data is unexpectedly small.")
            temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    return {
        "official_url": url,
        "size_bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "path": str(target),
    }


def _tesseract_config(model: ModelConfig, psm: int | None) -> str:
    parts: list[str] = []
    if model.tessdata_dir is not None:
        parts.extend(["--tessdata-dir", f'"{model.tessdata_dir}"'])
    if model.oem is not None:
        parts.extend(["--oem", str(model.oem)])
    if psm is not None:
        parts.extend(["--psm", str(psm)])
    return " ".join(parts)


def check_model_compatibility(model: ModelConfig) -> tuple[bool, str | None]:
    probe = Image.new("RGB", (640, 120), "white")
    try:
        draw = ImageDraw.Draw(probe)
        draw.text((24, 34), "OCR compatibility probe 123", fill="black")
        text = pytesseract.image_to_string(
            probe,
            lang="eng",
            config=_tesseract_config(model, 6 if model.oem is not None else None),
            timeout=30,
        )
        return True, None if text.strip() else "probe returned no text"
    except Exception as error:
        return False, type(error).__name__
    finally:
        probe.close()


def render_page(document: pdfium.PdfDocument, page_number: int, dpi: int) -> Image.Image:
    page = document[page_number - 1]
    bitmap = None
    try:
        bitmap = page.render(scale=dpi / 72)
        return bitmap.to_pil().copy()
    finally:
        if bitmap is not None:
            bitmap.close()
        page.close()


def otsu_threshold(image: Image.Image) -> int:
    return ImagePreprocessor().otsu_threshold(image)


def estimate_skew_angle(image: Image.Image) -> float:
    return ImagePreprocessor().estimate_skew_angle(
        image,
        max_width=MAX_DESKEW_WIDTH,
    )


def preprocess_image(
    image: Image.Image,
    method: str,
) -> tuple[Image.Image, float | None]:
    return ImagePreprocessor().preprocess_method(image, method)


def safe_stem(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem)[:80] or "document"


def run_one_configuration(
    *,
    document: pdfium.PdfDocument,
    pdf_path: Path,
    page_number: int,
    model: ModelConfig,
    dpi: int,
    psm: int | None,
    preprocessing: str,
    output_dir: Path,
    experiment: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    rendered: Image.Image | None = None
    processed: Image.Image | None = None
    output_path: Path | None = None
    deskew_angle: float | None = None
    render_seconds = 0.0
    preprocessing_seconds = 0.0
    ocr_seconds = 0.0
    try:
        stage_started = time.perf_counter()
        rendered = render_page(document, page_number, dpi)
        render_seconds = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        processed, deskew_angle = preprocess_image(rendered, preprocessing)
        preprocessing_seconds = time.perf_counter() - stage_started

        stage_started = time.perf_counter()
        try:
            text = pytesseract.image_to_string(
                processed,
                lang="eng",
                config=_tesseract_config(model, psm),
                timeout=OCR_TIMEOUT_SECONDS,
            )
        finally:
            ocr_seconds = time.perf_counter() - stage_started

        output_path = output_dir / (
            f"{safe_stem(pdf_path)}-{experiment or 'custom'}-p{page_number}-{model.name}-"
            f"{dpi}dpi-psm{psm or 'default'}-{preprocessing}.txt"
        )
        output_path.write_text(text, encoding="utf-8")
        return {
            "input_pdf": pdf_path.name,
            "source_pdf": str(pdf_path.resolve().relative_to(PROJECT_ROOT)),
            "page": page_number,
            "experiment": experiment,
            "model": model.name,
            "oem": model.oem if model.oem is not None else "installed-default",
            "psm": psm if psm is not None else "installed-default",
            "oem_argument": model.oem,
            "psm_argument": psm,
            "language": "eng",
            "tesseract_config": _tesseract_config(model, psm),
            "dpi": dpi,
            "preprocessing": preprocessing,
            "deskew_angle_degrees": deskew_angle,
            "render_seconds": round(render_seconds, 4),
            "preprocessing_seconds": round(preprocessing_seconds, 4),
            "ocr_seconds": round(ocr_seconds, 4),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "output_file": str(output_path.relative_to(output_dir.parent)),
            "status": "ok",
        }
    except Exception as error:
        return {
            "input_pdf": pdf_path.name,
            "source_pdf": str(pdf_path.resolve().relative_to(PROJECT_ROOT)),
            "page": page_number,
            "experiment": experiment,
            "model": model.name,
            "oem": model.oem if model.oem is not None else "installed-default",
            "psm": psm if psm is not None else "installed-default",
            "oem_argument": model.oem,
            "psm_argument": psm,
            "language": "eng",
            "tesseract_config": _tesseract_config(model, psm),
            "dpi": dpi,
            "preprocessing": preprocessing,
            "deskew_angle_degrees": deskew_angle,
            "render_seconds": round(render_seconds, 4),
            "preprocessing_seconds": round(preprocessing_seconds, 4),
            "ocr_seconds": round(ocr_seconds, 4),
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "error_class": type(error).__name__,
            "status": "error",
        }
    finally:
        if processed is not None:
            processed.close()
        if rendered is not None:
            rendered.close()


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[configuration_key(row)].append(row)

    configurations = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        successful = [row for row in group if row.get("status") == "ok"]
        configurations.append(
            {
                "model": key[0],
                "oem": key[1],
                "psm": key[2],
                "dpi": key[3],
                "preprocessing": key[4],
                "experiment": key[5],
                "pages": len(successful),
                "failed_runs": sum(row.get("status") == "error" for row in group),
                "not_run_runs": sum(row.get("status") == "not_run" for row in group),
                "average_ocr_seconds_per_page": (
                    round(statistics.fmean(row["ocr_seconds"] for row in successful), 4)
                    if successful
                    else None
                ),
                "average_elapsed_seconds_per_page": (
                    round(
                        statistics.fmean(row["elapsed_seconds"] for row in successful),
                        4,
                    )
                    if successful
                    else None
                ),
                "total_elapsed_seconds": round(
                    sum(row.get("elapsed_seconds", 0) for row in successful),
                    4,
                ),
            }
        )
    return {
        "successful_runs": sum(row["status"] == "ok" for row in rows),
        "failed_runs": sum(row["status"] == "error" for row in rows),
        "not_run_runs": sum(row["status"] == "not_run" for row in rows),
        "configurations": configurations,
    }


def normalize_for_scoring(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def edit_error_counts(
    reference: list[str],
    hypothesis: list[str],
) -> dict[str, int]:
    previous = [
        (column, 0, 0, column)
        for column in range(len(hypothesis) + 1)
    ]
    for row_index, reference_item in enumerate(reference, start=1):
        current = [(row_index, 0, row_index, 0)]
        for column, hypothesis_item in enumerate(hypothesis, start=1):
            if reference_item == hypothesis_item:
                current.append(previous[column - 1])
                continue
            substitution = previous[column - 1]
            deletion = previous[column]
            insertion = current[column - 1]
            candidates = (
                (
                    (
                        substitution[0] + 1,
                        substitution[1] + 1,
                        substitution[2],
                        substitution[3],
                    ),
                    0,
                ),
                (
                    (
                        deletion[0] + 1,
                        deletion[1],
                        deletion[2] + 1,
                        deletion[3],
                    ),
                    1,
                ),
                (
                    (
                        insertion[0] + 1,
                        insertion[1],
                        insertion[2],
                        insertion[3] + 1,
                    ),
                    2,
                ),
            )
            current.append(min(candidates, key=lambda item: (item[0][0], item[1]))[0])
        previous = current
    distance, substitutions, deletions, insertions = previous[-1]
    return {
        "distance": distance,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
    }


def calculate_error_metrics(reference: str, hypothesis: str) -> dict[str, Any]:
    normalized_reference = normalize_for_scoring(reference)
    normalized_hypothesis = normalize_for_scoring(hypothesis)
    reference_words = normalized_reference.split()
    hypothesis_words = normalized_hypothesis.split()
    word_errors = edit_error_counts(reference_words, hypothesis_words)
    character_errors = edit_error_counts(
        list(normalized_reference),
        list(normalized_hypothesis),
    )
    return {
        "wer": (
            word_errors["distance"] / len(reference_words)
            if reference_words
            else None
        ),
        "cer": (
            character_errors["distance"] / len(normalized_reference)
            if normalized_reference
            else None
        ),
        "reference_word_count": len(reference_words),
        "reference_character_count": len(normalized_reference),
        "word_errors": word_errors,
        "character_errors": character_errors,
    }


def read_ground_truth(
    ground_truth_dir: Path | None,
    page_number: int,
    source_pdf: str | None = None,
) -> tuple[str, str | None]:
    if ground_truth_dir is None:
        return "missing_directory", None
    manifest_path = ground_truth_dir / "manifest.json"
    if not manifest_path.is_file():
        return "missing_manifest", None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return "invalid_manifest", None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), dict):
        return "invalid_manifest", None
    if source_pdf is not None:
        manifest_source = manifest.get("source_pdf")
        if not isinstance(manifest_source, str):
            return "missing_source_pdf", None
        if (PROJECT_ROOT / manifest_source).resolve() != (
            PROJECT_ROOT / source_pdf
        ).resolve():
            return "source_pdf_mismatch", None
    page_record = manifest["pages"].get(str(page_number))
    if not isinstance(page_record, dict):
        return "missing_reference", None
    status = page_record.get("status")
    if status != "verified":
        return str(status or "invalid_status"), None
    filename = page_record.get("file")
    if not isinstance(filename, str):
        return "invalid_manifest", None
    reference_path = (ground_truth_dir / filename).resolve()
    try:
        reference_path.relative_to(ground_truth_dir.resolve())
    except ValueError:
        return "invalid_reference_path", None
    try:
        reference = reference_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return "missing_reference_file", None
    except (OSError, UnicodeDecodeError):
        return "invalid_reference_file", None
    if reference.lstrip().startswith("MANUAL TRANSCRIPTION REQUIRED"):
        return "placeholder_reference", None
    if not normalize_for_scoring(reference):
        return "empty_reference", None
    return "verified", reference


def output_path_for_row(row: dict[str, Any], run_dir: Path) -> Path:
    source_dir = row.get("source_run_directory")
    base_dir = Path(source_dir) if source_dir else run_dir
    return base_dir / str(row["output_file"])


def add_accuracy_metrics(
    row: dict[str, Any],
    run_dir: Path,
    ground_truth_dir: Path | None,
) -> None:
    if row.get("status") == "not_run":
        row.setdefault("accuracy_status", "not_run")
        return
    if row.get("status") != "ok":
        row["accuracy_status"] = "ocr_error"
        return
    if row.get("page") is None:
        row["accuracy_status"] = "ocr_error"
        return
    source_pdf = row.get("source_pdf")
    if not isinstance(source_pdf, str):
        row["accuracy_status"] = "missing_source_pdf"
        return
    verification_status, reference = read_ground_truth(
        ground_truth_dir,
        int(row["page"]),
        source_pdf,
    )
    row["accuracy_status"] = verification_status
    if verification_status != "verified" or reference is None:
        return
    try:
        hypothesis = output_path_for_row(row, run_dir).read_text(encoding="utf-8")
    except FileNotFoundError:
        row["ocr_output_status"] = "missing"
        row["accuracy_status"] = "missing_ocr_output"
        return
    except (OSError, UnicodeDecodeError):
        row["ocr_output_status"] = "unreadable"
        row["accuracy_status"] = "invalid_ocr_output"
        return
    row["ocr_output_status"] = "readable" if hypothesis.strip() else "empty"
    metrics = calculate_error_metrics(reference, hypothesis)
    row.update(
        {
            "wer": metrics["wer"],
            "cer": metrics["cer"],
            "reference_word_count": metrics["reference_word_count"],
            "reference_character_count": metrics["reference_character_count"],
            "word_errors": metrics["word_errors"],
            "character_errors": metrics["character_errors"],
        }
    )
    if metrics["wer"] is None or metrics["cer"] is None:
        row["accuracy_status"] = "empty_reference"


def configuration_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("model"),
        row.get("oem"),
        row.get("psm"),
        row.get("dpi"),
        row.get("preprocessing"),
        row.get("experiment"),
    )


def summarize_accuracy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[configuration_key(row)].append(row)

    configurations = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        eligible = [
            row
            for row in group
            if row.get("accuracy_status") == "verified"
            and row.get("wer") is not None
            and row.get("cer") is not None
        ]
        total_word_errors = sum(row["word_errors"]["distance"] for row in eligible)
        total_reference_words = sum(
            row["reference_word_count"] for row in eligible
        )
        total_character_errors = sum(
            row["character_errors"]["distance"] for row in eligible
        )
        total_reference_characters = sum(
            row["reference_character_count"] for row in eligible
        )
        successful = [row for row in group if row.get("status") == "ok"]
        configurations.append(
            {
                "model": key[0],
                "oem": key[1],
                "psm": key[2],
                "dpi": key[3],
                "preprocessing": key[4],
                "experiment": key[5],
                "verified_pages": len(eligible),
                "successful_pages": len(successful),
                "failed_runs": sum(row.get("status") == "error" for row in group),
                "not_run_runs": sum(row.get("status") == "not_run" for row in group),
                "missing_ocr_outputs": sum(
                    row.get("accuracy_status") == "missing_ocr_output"
                    for row in group
                ),
                "unreadable_ocr_outputs": sum(
                    row.get("accuracy_status") == "invalid_ocr_output"
                    for row in group
                ),
                "empty_ocr_outputs": sum(
                    row.get("ocr_output_status") == "empty" for row in group
                ),
                "wer_micro": (
                    total_word_errors / total_reference_words
                    if total_reference_words
                    else None
                ),
                "wer_macro": (
                    statistics.fmean(row["wer"] for row in eligible)
                    if eligible
                    else None
                ),
                "cer_micro": (
                    total_character_errors / total_reference_characters
                    if total_reference_characters
                    else None
                ),
                "cer_macro": (
                    statistics.fmean(row["cer"] for row in eligible)
                    if eligible
                    else None
                ),
                "average_elapsed_seconds_per_page": (
                    statistics.fmean(row["elapsed_seconds"] for row in successful)
                    if successful
                    else None
                ),
                "total_elapsed_seconds": sum(
                    row["elapsed_seconds"] for row in successful
                ),
                "per_page": [
                    {
                        "page": row.get("page"),
                        "input_pdf": row.get("source_pdf", row.get("input_pdf")),
                        "verification_status": row.get("accuracy_status"),
                        "wer": row.get("wer"),
                        "cer": row.get("cer"),
                        "elapsed_seconds": row.get("elapsed_seconds"),
                        "ocr_seconds": row.get("ocr_seconds"),
                        "ocr_output_status": row.get("ocr_output_status"),
                        "ocr_status": row.get("status"),
                    }
                    for row in sorted(group, key=lambda item: item.get("page", 0))
                ],
            }
        )
    return {"configurations": configurations}


def rank_configurations(
    accuracy_summary: dict[str, Any],
) -> dict[str, Any]:
    configurations = accuracy_summary["configurations"]
    maximum_successful_pages = max(
        (row["successful_pages"] for row in configurations),
        default=0,
    )
    maximum_verified_pages = max(
        (row["verified_pages"] for row in configurations),
        default=0,
    )
    maximum_coverage = {
        tuple(
            sorted(
                (page["input_pdf"], page["page"])
                for page in row["per_page"]
                if page["verification_status"] == "verified"
                and page["wer"] is not None
                and page["cer"] is not None
            )
        )
        for row in configurations
        if row["verified_pages"] == maximum_verified_pages
        and maximum_verified_pages > 0
    }
    eligible = [
        row
        for row in configurations
        if row["wer_micro"] is not None
        and row["cer_micro"] is not None
        and row["average_elapsed_seconds_per_page"] is not None
        and row["verified_pages"] == maximum_verified_pages
        and maximum_verified_pages > 0
        and len(maximum_coverage) == 1
        and tuple(
            sorted(
                (page["input_pdf"], page["page"])
                for page in row["per_page"]
                if page["verification_status"] == "verified"
                and page["wer"] is not None
                and page["cer"] is not None
            )
        )
        == next(iter(maximum_coverage))
    ]
    if not eligible:
        return {
            "best_accuracy": None,
            "fastest": min(
                (
                    row
                    for row in configurations
                    if row["average_elapsed_seconds_per_page"] is not None
                    and row["successful_pages"] == maximum_successful_pages
                    and maximum_successful_pages > 0
                ),
                key=lambda row: row["average_elapsed_seconds_per_page"],
                default=None,
            ),
            "best_accuracy_speed_tradeoff": None,
        }
    best_accuracy = min(
        eligible,
        key=lambda row: (
            (row["wer_micro"] + row["cer_micro"]) / 2,
            row["average_elapsed_seconds_per_page"],
        ),
    )
    fastest = min(
        (
            row
            for row in configurations
            if row["average_elapsed_seconds_per_page"] is not None
            and row["successful_pages"] == maximum_successful_pages
            and maximum_successful_pages > 0
        ),
        key=lambda row: row["average_elapsed_seconds_per_page"],
        default=None,
    )
    best_combined_error = (
        best_accuracy["wer_micro"] + best_accuracy["cer_micro"]
    ) / 2
    tradeoff_candidates = [
        row
        for row in eligible
        if (row["wer_micro"] + row["cer_micro"]) / 2
        <= best_combined_error * 1.05
    ]
    tradeoff = min(
        tradeoff_candidates,
        key=lambda row: row["average_elapsed_seconds_per_page"],
        default=best_accuracy,
    )
    return {
        "best_accuracy": best_accuracy,
        "fastest": fastest,
        "best_accuracy_speed_tradeoff": tradeoff,
    }


def select_best_preprocessing(
    rows: list[dict[str, Any]],
) -> str | None:
    experiment_ids = tuple(EXPERIMENT_PREPROCESSING)
    experiment_rows = {
        experiment: [
            row for row in rows if row.get("experiment") == experiment
        ]
        for experiment in experiment_ids
    }
    if any(not group for group in experiment_rows.values()):
        return None

    coverage_by_experiment: dict[str, set[tuple[str, int]]] = {}
    for experiment, group in experiment_rows.items():
        coverage_by_experiment[experiment] = {
            (
                str(row.get("source_pdf", row.get("input_pdf"))),
                int(row["page"]),
            )
            for row in group
            if row.get("status") == "ok"
            and row.get("accuracy_status") == "verified"
            and row.get("wer") is not None
            and row.get("cer") is not None
        }
    coverage_values = list(coverage_by_experiment.values())
    if not coverage_values[0] or any(
        coverage != coverage_values[0] for coverage in coverage_values[1:]
    ):
        return None

    candidates: list[tuple[float, float, str]] = []
    for experiment, group in experiment_rows.items():
        eligible = [
            row
            for row in group
            if row.get("status") == "ok"
            and row.get("accuracy_status") == "verified"
            and row.get("wer") is not None
            and row.get("cer") is not None
        ]
        total_words = sum(row["reference_word_count"] for row in eligible)
        total_characters = sum(
            row["reference_character_count"] for row in eligible
        )
        if not total_words or not total_characters:
            return None
        wer = sum(row["word_errors"]["distance"] for row in eligible) / total_words
        cer = (
            sum(row["character_errors"]["distance"] for row in eligible)
            / total_characters
        )
        average_elapsed = statistics.fmean(
            row["elapsed_seconds"] for row in eligible
        )
        candidates.append(
            (
                (wer + cer) / 2,
                average_elapsed,
                EXPERIMENT_PREPROCESSING[experiment],
            )
        )
    return min(candidates)[2]


def configuration_label(row: dict[str, Any]) -> str:
    return (
        f"{row.get('experiment') + ' / ' if row.get('experiment') else ''}"
        f"{row.get('model', 'unknown')} / OEM {row.get('oem', 'N/A')} / "
        f"PSM {row.get('psm', 'N/A')} / {row.get('dpi', 'N/A')} DPI / "
        f"{row.get('preprocessing', 'N/A')}"
    )


def write_accuracy_report(
    run_dir: Path,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    accuracy = summary["accuracy"]
    rankings = summary["rankings"]
    ground_truth = manifest.get("ground_truth_dir")
    page_status = {
        str(page): status
        for page, status in sorted(
            (
                (row.get("page"), row.get("accuracy_status"))
                for row in rows
                if row.get("page") is not None
                and row.get("experiment") in (None, "A")
                and row.get("accuracy_status") not in {"ocr_error", "not_run"}
            ),
            key=lambda item: item[0],
        )
    }
    config_rows = accuracy["configurations"]
    lines = [
        "# OCR Ground-Truth Accuracy Validation",
        "",
        f"- Input PDF: `{Path(manifest['input_pdfs'][0]).name}`",
        f"- Pages: {', '.join(manifest['selected_pages'])}",
        f"- Ground-truth directory: `{ground_truth or 'not supplied'}`",
        f"- Tesseract: `{manifest['tesseract']['version']}`",
        f"- Benchmark run: `{run_dir.name}`",
        f"- Successful configurations: `{summary['successful_runs']}`",
        f"- Failed configurations: `{summary['failed_runs']}`",
        f"- Not-run configurations: `{summary.get('not_run_runs', 0)}`",
        f"- Total OCR elapsed time: `{summary['total_elapsed_seconds']:.3f}s`",
        f"- Wall time for this run: "
        f"`{summary['benchmark_wall_seconds']:.3f}s`",
        "",
        "## Ground-truth verification",
        "",
        "| Page | Reference file | Status |",
        "|---:|---|---|",
    ]
    gt_manifest_path = (
        Path(ground_truth) / "manifest.json" if ground_truth else None
    )
    gt_pages: dict[str, Any] = {}
    if gt_manifest_path is not None and gt_manifest_path.is_file():
        try:
            gt_pages = json.loads(
                gt_manifest_path.read_text(encoding="utf-8")
            ).get("pages", {})
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            gt_pages = {}
    for page in manifest["selected_pages"]:
        record = gt_pages.get(str(page), {})
        status = page_status.get(str(page), record.get("status", "missing"))
        lines.append(
            f"| {page} | `{record.get('file', 'not supplied')}` | {status} |"
        )
    lines.extend(
        [
            "",
            "Only references explicitly marked `verified` in "
            "`ground_truth/manifest.json` contribute to WER/CER or accuracy "
            "rankings. Unverified, missing, empty, or invalid references are "
            "excluded rather than treated as valid ground truth. Rankings "
            "include only configurations with matching page coverage.",
            "",
            "## OCR engine and trained data",
            "",
            f"- Installed Tesseract: `{manifest['tesseract']['version']}`",
            f"- Python packages: `{manifest['python_packages']}`",
            "",
            "| Model | Compatible | Trained-data source | Bytes | SHA-256 |",
            "|---|---|---|---:|---|",
        ]
    )
    installed_data = manifest["tesseract"].get("eng_traineddata") or {}
    lines.append(
        f"| installed-default | "
        f"{manifest['compatibility_probes'].get('installed-default', {}).get('compatible', False)} | "
        "installed English data | "
        f"{installed_data.get('size_bytes', 'N/A')} | "
        f"`{installed_data.get('sha256', 'N/A')}` |"
    )
    for model_name, metadata in manifest.get("downloaded_models", {}).items():
        compatible = manifest["compatibility_probes"].get(
            model_name, {}
        ).get("compatible", False)
        lines.append(
            f"| {model_name} (OEM 1) | {compatible} | "
            f"`{metadata['official_url']}` | {metadata['size_bytes']} | "
            f"`{metadata['sha256']}` |"
        )
    lines.extend(
        [
            "",
            "## Transcription and scoring rules",
            "",
            "- Compare manually verified printed text only; exclude logos, "
            "signatures, stamps, and handwriting unless separately transcribed "
            "and reviewed.",
            "- For tables, preserve row order and cell values; represent each "
            "row as cells separated by ` | `.",
            "- Normalize with Unicode NFKC, case-folding, and collapse all "
            "whitespace runs to one ASCII space.",
            "- Keep punctuation, numbers, and words; do not strip tokens.",
            "- WER tokenizes on whitespace. CER uses the normalized character "
            "sequence, including spaces and punctuation.",
            "- WER = word edit distance / normalized reference word count; "
            "CER = character edit distance / normalized reference character "
            "count. Empty references have undefined metrics.",
            "- Lower WER and CER indicate fewer recognition errors.",
            "- OCR execution time is recorded separately from total elapsed "
            "time, which includes rendering and preprocessing.",
            "",
            "## Tested configurations",
            "",
        ]
    )
    if manifest.get("experiment_matrix"):
        lines.extend(
            [
                "The A-H experiment matrix uses English (`eng`) at 144 DPI "
                "for the same selected pages. A omits OEM and PSM arguments "
                "so the installed Tesseract defaults apply; the manifest "
                "records that omission rather than assuming a numeric PSM. "
                "B-E use the installed English data with OEM 1 / PSM 3. "
                "F-H use the B-E preprocessing winner only when all four "
                "experiments have matching verified-page coverage.",
                "",
                f"- Selected preprocessing for F-H: "
                f"`{manifest.get('best_preprocessing') or 'not selected'}`",
                f"- Selection status: "
                f"`{manifest.get('best_preprocessing_selection_status', 'not applicable')}`",
                "- Selection rule: lowest mean of micro WER and CER over the "
                "same verified pages; ties use elapsed time.",
                "",
                "| Experiment | Preprocessing | OEM argument | PSM argument | DPI |",
                "|---|---|---|---|---:|",
            ]
        )
        for definition in manifest.get("experiment_definitions", []):
            preprocessing = definition.get("preprocessing", "best B-E result")
            preprocessing = PREPROCESSING_DESCRIPTIONS.get(
                preprocessing,
                preprocessing,
            )
            lines.append(
                f"| {definition['experiment']} | {preprocessing} | "
                f"{definition.get('oem', 'not selected')} | "
                f"{definition.get('psm', 'not selected')} | "
                f"{definition['dpi']} |"
            )
    else:
        lines.extend(
            [
                "The standard matrix uses the installed default and available "
                "official trained-data models, with configured DPI, PSM, and "
                "preprocessing values recorded in each run.",
            ]
        )
    lines.extend(
        [
            "",
            "| Experiment | Model | OEM | PSM | DPI | Preprocessing | Verified pages | WER micro | CER micro | WER macro | CER macro | Avg s/page | Total s | Failed | Not run |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in config_rows:
        wer_micro = "N/A" if row["wer_micro"] is None else f"{row['wer_micro']:.4f}"
        cer_micro = "N/A" if row["cer_micro"] is None else f"{row['cer_micro']:.4f}"
        wer_macro = "N/A" if row["wer_macro"] is None else f"{row['wer_macro']:.4f}"
        cer_macro = "N/A" if row["cer_macro"] is None else f"{row['cer_macro']:.4f}"
        average = (
            "N/A"
            if row["average_elapsed_seconds_per_page"] is None
            else f"{row['average_elapsed_seconds_per_page']:.3f}"
        )
        lines.append(
            f"| {row.get('experiment') or 'n/a'} | {row['model']} | {row['oem']} | "
            f"{row['psm']} | {row['dpi']} | "
            f"{row['preprocessing']} | {row['verified_pages']} | {wer_micro} | "
            f"{cer_micro} | {wer_macro} | {cer_macro} | {average} | "
            f"{row['total_elapsed_seconds']:.3f} | {row['failed_runs']} | "
            f"{row['not_run_runs']} |"
        )
    lines.extend(
        [
            "",
            "## Page-level results",
            "",
            "| Model / OEM / PSM / DPI / preprocessing | Page | Reference status | WER | CER | OCR s | Total s | Output | OCR status |",
            "|---|---:|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in rows:
        wer = "N/A" if row.get("wer") is None else f"{row['wer']:.4f}"
        cer = "N/A" if row.get("cer") is None else f"{row['cer']:.4f}"
        label = configuration_label(row)
        lines.append(
            f"| {label} | {row.get('page', 'N/A')} | "
            f"{row.get('accuracy_status', 'not evaluated')} | {wer} | {cer} | "
            f"{row.get('ocr_seconds', 0):.3f} | "
            f"{row.get('elapsed_seconds', 0):.3f} | "
            f"{row.get('ocr_output_status', 'N/A')} | "
            f"{row.get('status', 'N/A')} |"
        )
    lines.extend(["", "## Rankings and recommendation", ""])
    best = rankings["best_accuracy"]
    fastest = rankings["fastest"]
    tradeoff = rankings["best_accuracy_speed_tradeoff"]
    lines.append(
        f"- Best accuracy (lowest mean of micro WER and CER): "
        f"`{configuration_label(best)}`"
        if best
        else "- Best accuracy: unavailable until verified references exist."
    )
    lines.append(
        f"- Fastest: `{configuration_label(fastest)}` "
        f"({fastest['average_elapsed_seconds_per_page']:.3f} s/page)"
        if fastest
        else "- Fastest: unavailable because no successful OCR runs exist."
    )
    lines.append(
        f"- Best accuracy/speed trade-off: `{configuration_label(tradeoff)}` "
        f"(fastest configuration within 5% of the best combined error rate)"
        if tradeoff
        else "- Best accuracy/speed trade-off: unavailable until verified "
        "references exist."
    )
    if best is None:
        lines.append(
            "- Recommendation: do not claim an accuracy winner or change "
            "production OCR based on this run. Verify the reference files, "
            "then run the evaluator again."
        )
    errors = [row for row in rows if row.get("status") == "error"]
    not_run = [row for row in rows if row.get("status") == "not_run"]
    empty_outputs = [
        row for row in rows if row.get("ocr_output_status") == "empty"
    ]
    lines.extend(["", "## Failures and recognition differences", ""])
    if errors:
        lines.extend(
            f"- {configuration_label(row)} page "
            f"{row.get('page', 'unknown')}: {row.get('error_class', 'OCR error')}"
            for row in errors
        )
    else:
        lines.append("- No OCR configuration failures.")
    lines.extend(
        f"- {configuration_label(row)} not run: "
        f"{row.get('skip_reason', 'not available')}"
        for row in not_run
    )
    lines.extend(
        f"- {configuration_label(row)} page {row.get('page', 'unknown')}: "
        "OCR returned an empty text file; the empty hypothesis remains scored."
        for row in empty_outputs
    )
    if not best:
        lines.append(
            "- Recognition-difference examples are deferred because no "
            "verified reference text is available. Unverified text is not "
            "used to label errors in headings, numbers, technical terms, or "
            "table cells."
        )
    lines.extend(
        [
            "",
            "## Limitations and next steps",
            "",
            "- This sample covers only selected pages from one scanned PDF; "
            "results may not generalize to other documents or layouts.",
            "- Any unverified reference is excluded from accuracy metrics and "
            "rankings.",
            "- Review each reference against the rendered page image and set "
            "its manifest status to `verified` only after review.",
        ]
    )
    if manifest.get("experiment_matrix"):
        lines.append(
            "- After verifying the references, rerun the A-H matrix with "
            "`--experiment-matrix --ground-truth-dir <ground-truth-dir>`; "
            "this is required to select the B-E preprocessing winner and run F-H."
        )
    else:
        lines.append(
            "- Re-evaluate this run with "
            "`--evaluate-run <run-dir> --ground-truth-dir <ground-truth-dir>`."
        )
    lines.extend(
        [
            "- Stage 1 OCR outputs are reused when requested; those files are "
            "read-only and are not rewritten.",
            "",
        ]
    )
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _source_pdf_for_row(
    row: dict[str, Any],
    input_pdfs: list[str],
) -> str | None:
    source_pdf = row.get("source_pdf")
    if isinstance(source_pdf, str):
        return source_pdf
    input_name = row.get("input_pdf")
    matches = [
        input_pdf
        for input_pdf in input_pdfs
        if Path(input_pdf).name == input_name
    ]
    return matches[0] if len(matches) == 1 else None


def _validate_ground_truth_directory(
    ground_truth_dir: Path | None,
    parser: argparse.ArgumentParser,
) -> Path | None:
    if ground_truth_dir is None:
        return None
    resolved = ground_truth_dir.resolve()
    try:
        resolved.relative_to(WORK_ROOT.resolve())
    except ValueError:
        parser.error(f"Ground-truth files must be under {WORK_ROOT}.")
    return resolved


def _evaluate_run(
    run_dir: Path,
    ground_truth_dir: Path | None,
    parser: argparse.ArgumentParser,
) -> int:
    run_dir = run_dir.resolve()
    try:
        run_dir.relative_to((WORK_ROOT / "results").resolve())
    except ValueError:
        parser.error("Evaluation runs must be under data/ocr_benchmark/results.")
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        parser.error(f"Run manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("benchmark_stage") != "accuracy_validation":
        parser.error(
            "Only an accuracy-validation run can be reevaluated; "
            "Stage 1 outputs are read-only."
        )
    try:
        rows = _read_rows(run_dir / "runs.jsonl")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        parser.error(f"Could not read run records: {type(error).__name__}")
    for row in rows:
        row.pop("wer", None)
        row.pop("cer", None)
        row.pop("reference_word_count", None)
        row.pop("reference_character_count", None)
        row.pop("word_errors", None)
        row.pop("character_errors", None)
        row["source_pdf"] = _source_pdf_for_row(
            row,
            manifest.get("input_pdfs", []),
        )
        add_accuracy_metrics(row, run_dir, ground_truth_dir)
    _write_rows(run_dir / "runs.jsonl", rows)
    summary = summarize_rows(rows)
    summary["accuracy"] = summarize_accuracy(rows)
    summary["rankings"] = rank_configurations(summary["accuracy"])
    summary["total_elapsed_seconds"] = sum(
        row.get("elapsed_seconds", 0)
        for row in rows
        if row.get("status") == "ok"
    )
    summary["benchmark_wall_seconds"] = manifest.get(
        "benchmark_wall_seconds",
        summary.get("benchmark_wall_seconds"),
    )
    summary["run_directory"] = str(run_dir)
    manifest["ground_truth_dir"] = (
        str(ground_truth_dir) if ground_truth_dir else None
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    write_accuracy_report(run_dir, manifest, summary, rows)
    print(
        f"Evaluated {len(rows)} runs; "
        f"{sum(row.get('accuracy_status') == 'verified' for row in rows)} "
        "page/config references scored."
    )
    print(f"Report saved under {run_dir / 'report.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark installed and official Tesseract models, then score "
            "outputs against manually verified references."
        )
    )
    parser.add_argument("--pdf", type=Path, nargs="+")
    parser.add_argument(
        "--pages",
        type=parse_pages,
        help="1-based comma-separated page numbers; defaults to page 1.",
    )
    parser.add_argument(
        "--controlled",
        action="store_true",
        help="Use the reduced matrix: original/threshold preprocessing only.",
    )
    parser.add_argument(
        "--experiment-matrix",
        action="store_true",
        help="Run the comparable A-H preprocessing and OEM/PSM experiment matrix.",
    )
    parser.add_argument(
        "--reuse-run",
        type=Path,
        help="Reuse matching read-only OCR outputs from a prior run.",
    )
    parser.add_argument(
        "--ground-truth-dir",
        type=Path,
        help="Directory with manifest.json and page-NNN.txt references.",
    )
    parser.add_argument(
        "--evaluate-run",
        type=Path,
        help="Recalculate accuracy for an existing accuracy-validation run.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download official English trained data into the benchmark directory.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=WORK_ROOT,
        help=f"Benchmark-only output directory (must be under {WORK_ROOT}).",
    )
    args = parser.parse_args()

    ground_truth_dir = _validate_ground_truth_directory(
        args.ground_truth_dir,
        parser,
    )
    if args.evaluate_run is not None:
        if (
            args.pdf
            or args.pages
            or args.reuse_run
            or args.download_models
            or args.experiment_matrix
            or args.controlled
        ):
            parser.error(
                "--evaluate-run cannot be combined with OCR input or model options."
            )
        return _evaluate_run(args.evaluate_run, ground_truth_dir, parser)
    if args.experiment_matrix and (
        args.controlled or args.reuse_run or args.download_models
    ):
        parser.error(
            "--experiment-matrix cannot be combined with --controlled, "
            "--reuse-run, or --download-models."
        )
    if not args.pdf:
        parser.error("--pdf is required unless --evaluate-run is used.")
    if args.reuse_run and not args.controlled:
        parser.error("--reuse-run is only supported with --controlled.")
    if args.reuse_run and len(args.pdf) != 1:
        parser.error("--reuse-run requires exactly one --pdf input.")

    work_dir = args.work_dir.resolve()
    try:
        work_dir.relative_to(WORK_ROOT.resolve())
    except ValueError:
        parser.error(f"--work-dir must be under {WORK_ROOT}.")

    pdf_paths: list[Path] = []
    for candidate in args.pdf:
        path = candidate.resolve()
        try:
            path.relative_to(PROJECT_ROOT)
        except ValueError:
            parser.error("PDF inputs must be inside the active project.")
        if not path.is_file() or path.suffix.lower() != ".pdf":
            parser.error(f"PDF input is missing or not a PDF: {candidate}")
        pdf_paths.append(path)

    reuse_dir: Path | None = None
    reuse_index: dict[tuple[Any, ...], dict[str, Any]] = {}
    if args.reuse_run is not None:
        reuse_dir = args.reuse_run.resolve()
        try:
            reuse_dir.relative_to((WORK_ROOT / "results").resolve())
        except ValueError:
            parser.error("--reuse-run must be under data/ocr_benchmark/results.")
        try:
            reuse_manifest = json.loads(
                (reuse_dir / "manifest.json").read_text(encoding="utf-8")
            )
            previous_rows = _read_rows(reuse_dir / "runs.jsonl")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            parser.error(f"Could not read --reuse-run metadata: {type(error).__name__}")
        expected_pdf = str(pdf_paths[0].relative_to(PROJECT_ROOT))
        if expected_pdf not in reuse_manifest.get("input_pdfs", []):
            parser.error("--reuse-run does not contain the selected input PDF.")
        for previous_row in previous_rows:
            if previous_row.get("page") is not None:
                reuse_index[
                    (int(previous_row["page"]), *configuration_key(previous_row))
                ] = previous_row

    work_dir.mkdir(parents=True, exist_ok=True)
    models_root = work_dir / "models"
    run_dir = (work_dir / "results") / datetime.now().strftime(
        "run-%Y%m%d-%H%M%S-%f"
    )
    output_dir = run_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=False)
    wall_started = time.perf_counter()
    system_info = installed_tesseract_info()
    model_metadata: dict[str, Any] = {}
    model_errors: dict[str, str] = {}
    external_models: list[ModelConfig] = []

    installed_model = ModelConfig("installed-default", None, oem=None)
    oem1_installed_model = ModelConfig("installed-eng-oem1", None, oem=1)
    if not args.experiment_matrix:
        for name, url in MODEL_SOURCES.items():
            target = models_root / name / "eng.traineddata"
            try:
                if args.download_models or target.is_file():
                    model_metadata[name] = download_model(name, url, target)
                    external_models.append(ModelConfig(name, target.parent, oem=1))
                else:
                    model_errors[name] = "not downloaded; use --download-models"
            except Exception as error:
                model_errors[name] = type(error).__name__

    model_configs = [installed_model, *external_models]
    if args.experiment_matrix:
        model_configs.append(oem1_installed_model)
    compatibility: dict[str, dict[str, Any]] = {}
    for model in model_configs:
        compatible, probe_note = check_model_compatibility(model)
        if (
            model.name in {"installed-default", "installed-eng-oem1"}
            and "eng" not in system_info["languages"]
        ):
            compatible = False
            probe_note = "installed English language data is unavailable"
        compatibility[model.name] = {
            "compatible": compatible,
            "probe_note": probe_note,
        }

    selected_pages = args.pages or [1]
    input_pdfs = [str(path.relative_to(PROJECT_ROOT)) for path in pdf_paths]
    manifest: dict[str, Any] = {
        "benchmark_stage": "accuracy_validation",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "language": "eng",
        "tesseract": system_info,
        "python_packages": {
            "pytesseract": package_version("pytesseract"),
            "pypdfium2": package_version("pypdfium2"),
            "pillow": package_version("Pillow"),
        },
        "downloaded_models": model_metadata,
        "model_download_errors": model_errors,
        "compatibility_probes": compatibility,
        "render_dpi": [144] if args.experiment_matrix else list(RENDER_DPI),
        "external_model_oem": 1,
        "psm_values": (
            [3, 4, 6, 11] if args.experiment_matrix else list(PSM_VALUES)
        ),
        "preprocessing": (
            sorted(
                {
                    "original",
                    *EXPERIMENT_PREPROCESSING.values(),
                }
            )
            if args.experiment_matrix
            else (
                list(CONTROLLED_PREPROCESSING)
                if args.controlled
                else list(PREPROCESSING)
            )
        ),
        "controlled_matrix": args.controlled,
        "experiment_matrix": args.experiment_matrix,
        "ocr_timeout_seconds": OCR_TIMEOUT_SECONDS,
        "input_pdfs": input_pdfs,
        "selected_pages": [str(page) for page in selected_pages],
        "ground_truth_dir": (
            str(ground_truth_dir) if ground_truth_dir else None
        ),
        "reused_from": str(reuse_dir) if reuse_dir else None,
    }
    if args.experiment_matrix:
        manifest.update(
            {
                "experiment_definitions": [
                    {
                        "experiment": definition.experiment,
                        "preprocessing": definition.preprocessing,
                        "oem": definition.oem,
                        "psm": definition.psm,
                        "dpi": definition.dpi,
                    }
                    for definition in build_experiment_configurations()
                ]
                + [
                    {
                        "experiment": experiment,
                        "preprocessing": "best verified result from B-E",
                        "oem": 1,
                        "psm": psm,
                        "dpi": 144,
                    }
                    for experiment, psm in EXPERIMENT_PSMS.items()
                ],
                "best_preprocessing": None,
                "best_preprocessing_selection_status": "pending",
                "best_preprocessing_selection_rule": (
                    "lowest mean of micro WER and CER over identical verified "
                    "pages; ties use elapsed time"
                ),
            }
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    rows: list[dict[str, Any]] = []

    def run_batch(
        configurations: list[BenchmarkConfiguration],
        *,
        append: bool = False,
    ) -> None:
        mode = "a" if append else "w"
        with (run_dir / "runs.jsonl").open(mode, encoding="utf-8") as results_file:
            for pdf_path in pdf_paths:
                source_pdf = str(pdf_path.relative_to(PROJECT_ROOT))
                try:
                    document = pdfium.PdfDocument(str(pdf_path))
                except Exception as error:
                    for page_number in selected_pages:
                        for configuration in configurations:
                            row = failed_configuration_row(
                                pdf_path,
                                source_pdf,
                                page_number,
                                configuration,
                                type(error).__name__,
                            )
                            rows.append(row)
                            results_file.write(json.dumps(row) + "\n")
                    continue

                try:
                    page_count = len(document)
                    for page_number in selected_pages:
                        for configuration in configurations:
                            model = configuration.model
                            if page_number > page_count:
                                row = failed_configuration_row(
                                    pdf_path,
                                    source_pdf,
                                    page_number,
                                    configuration,
                                    "PageOutOfRange",
                                )
                            elif not compatibility.get(model.name, {}).get(
                                "compatible", False
                            ):
                                row = failed_configuration_row(
                                    pdf_path,
                                    source_pdf,
                                    page_number,
                                    configuration,
                                    "IncompatibleModel",
                                )
                                row["error_detail"] = compatibility.get(
                                    model.name, {}
                                ).get("probe_note")
                            else:
                                expected_key = (
                                    model.name,
                                    (
                                        model.oem
                                        if model.oem is not None
                                        else "installed-default"
                                    ),
                                    (
                                        configuration.psm
                                        if configuration.psm is not None
                                        else "installed-default"
                                    ),
                                    configuration.dpi,
                                    configuration.preprocessing,
                                    configuration.experiment,
                                )
                                reused = reuse_index.get(
                                    (page_number, *expected_key)
                                )
                                if reused is not None:
                                    row = dict(reused)
                                    row["source_run_directory"] = str(reuse_dir)
                                    row["reused_from_stage1"] = True
                                    row["source_pdf"] = source_pdf
                                    row.setdefault(
                                        "experiment",
                                        configuration.experiment,
                                    )
                                else:
                                    row = run_one_configuration(
                                        document=document,
                                        pdf_path=pdf_path,
                                        page_number=page_number,
                                        model=model,
                                        dpi=configuration.dpi,
                                        psm=configuration.psm,
                                        preprocessing=configuration.preprocessing,
                                        output_dir=output_dir,
                                        experiment=configuration.experiment,
                                    )
                                add_accuracy_metrics(
                                    row,
                                    run_dir,
                                    ground_truth_dir,
                                )
                            rows.append(row)
                            results_file.write(json.dumps(row) + "\n")
                            results_file.flush()
                            print(
                                f"{row['status'].upper()} "
                                f"experiment={configuration.experiment or 'standard'} "
                                f"page={page_number} model={configuration.model.name} "
                                f"dpi={configuration.dpi} "
                                f"psm={configuration.psm or 'default'} "
                                f"preprocess={configuration.preprocessing} "
                                f"elapsed={row.get('elapsed_seconds', 0):.2f}s"
                            )
                finally:
                    document.close()

    def failed_configuration_row(
        pdf_path: Path,
        source_pdf: str,
        page_number: int,
        configuration: BenchmarkConfiguration,
        error_class: str,
    ) -> dict[str, Any]:
        model = configuration.model
        return {
            "input_pdf": pdf_path.name,
            "source_pdf": source_pdf,
            "page": page_number,
            "experiment": configuration.experiment,
            "model": model.name,
            "oem": model.oem if model.oem is not None else "installed-default",
            "psm": (
                configuration.psm
                if configuration.psm is not None
                else "installed-default"
            ),
            "oem_argument": model.oem,
            "psm_argument": configuration.psm,
            "language": "eng",
            "tesseract_config": _tesseract_config(model, configuration.psm),
            "dpi": configuration.dpi,
            "preprocessing": configuration.preprocessing,
            "render_seconds": 0.0,
            "preprocessing_seconds": 0.0,
            "ocr_seconds": 0.0,
            "elapsed_seconds": 0.0,
            "error_class": error_class,
            "status": "error",
            "accuracy_status": "ocr_error",
        }

    if args.experiment_matrix:
        matrix_models = {
            installed_model.name: installed_model,
            oem1_installed_model.name: oem1_installed_model,
        }
        preprocessing_definitions = build_experiment_configurations()
        preprocessing_batch = [
            BenchmarkConfiguration(
                model=matrix_models[definition.model],
                dpi=definition.dpi,
                psm=definition.psm,
                preprocessing=definition.preprocessing,
                experiment=definition.experiment,
            )
            for definition in preprocessing_definitions
        ]
        run_batch(preprocessing_batch)
        best_preprocessing = select_best_preprocessing(rows)
        if best_preprocessing is not None:
            manifest["best_preprocessing"] = best_preprocessing
            manifest["best_preprocessing_selection_status"] = (
                "selected_from_verified_B-E_with_matching_page_coverage"
            )
            for definition in manifest["experiment_definitions"]:
                if definition["experiment"] in EXPERIMENT_PSMS:
                    definition["preprocessing"] = best_preprocessing
            psm_definitions = build_experiment_configurations(
                best_preprocessing
            )[len(preprocessing_definitions) :]
            psm_batch = [
                BenchmarkConfiguration(
                    model=matrix_models[definition.model],
                    dpi=definition.dpi,
                    psm=definition.psm,
                    preprocessing=definition.preprocessing,
                    experiment=definition.experiment,
                )
                for definition in psm_definitions
            ]
            run_batch(psm_batch, append=True)
        else:
            manifest["best_preprocessing_selection_status"] = (
                "not_selected_no_matching_verified_B-E_pages"
            )
            with (run_dir / "runs.jsonl").open(
                "a",
                encoding="utf-8",
            ) as results_file:
                for pdf_path in pdf_paths:
                    source_pdf = str(pdf_path.relative_to(PROJECT_ROOT))
                    for page_number in selected_pages:
                        for experiment, psm in EXPERIMENT_PSMS.items():
                            configuration = BenchmarkConfiguration(
                                model=oem1_installed_model,
                                dpi=144,
                                psm=psm,
                                preprocessing="best_verified_B-E (not selected)",
                                experiment=experiment,
                            )
                            row = failed_configuration_row(
                                pdf_path,
                                source_pdf,
                                page_number,
                                configuration,
                                "BestPreprocessingUnavailable",
                            )
                            row.update(
                                {
                                    "status": "not_run",
                                    "accuracy_status": "not_run",
                                    "skip_reason": (
                                        "B-E require matching verified "
                                        "ground-truth pages before F-H can run."
                                    ),
                                }
                            )
                            rows.append(row)
                            results_file.write(json.dumps(row) + "\n")
    else:
        configurations: list[BenchmarkConfiguration] = []
        if compatibility["installed-default"]["compatible"]:
            configurations.append(
                BenchmarkConfiguration(installed_model, 144, None, "original")
            )
        preprocessing_methods = (
            CONTROLLED_PREPROCESSING if args.controlled else PREPROCESSING
        )
        for model in external_models:
            if not compatibility[model.name]["compatible"]:
                continue
            for dpi in RENDER_DPI:
                for psm in PSM_VALUES:
                    for preprocessing in preprocessing_methods:
                        configurations.append(
                            BenchmarkConfiguration(
                                model,
                                dpi,
                                psm,
                                preprocessing,
                            )
                        )
        run_batch(configurations)

    summary = summarize_rows(rows)
    summary["accuracy"] = summarize_accuracy(rows)
    summary["rankings"] = rank_configurations(summary["accuracy"])
    summary["total_elapsed_seconds"] = sum(
        row.get("elapsed_seconds", 0)
        for row in rows
        if row.get("status") == "ok"
    )
    summary["benchmark_wall_seconds"] = round(
        time.perf_counter() - wall_started,
        3,
    )
    summary["run_directory"] = str(run_dir)
    manifest["benchmark_wall_seconds"] = summary["benchmark_wall_seconds"]
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    write_accuracy_report(run_dir, manifest, summary, rows)
    print(
        f"Completed: {summary['successful_runs']} successful, "
        f"{summary['failed_runs']} failed; "
        f"wall time {summary['benchmark_wall_seconds']:.1f}s"
    )
    print(f"Results saved under {run_dir}")
    return 0 if summary["successful_runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
