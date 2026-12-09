"""Typed results and errors shared by OCR components."""

from __future__ import annotations

from dataclasses import dataclass

from .config import PageLayout, TesseractOEM, TesseractPSM


@dataclass(frozen=True, slots=True)
class PageAnalysisResult:
    image_width: int
    image_height: int
    image_dpi: tuple[float, float] | None
    mean_luminance: float
    luminance_stddev: float
    percentile_05_luminance: float
    percentile_95_luminance: float
    contrast: float
    foreground_density: float
    isolated_pixel_ratio: float
    estimated_line_count: int
    estimated_region_count: int
    layout: PageLayout
    layout_confidence: float
    recommended_psm: TesseractPSM
    is_blank: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WordConfidence:
    text: str
    confidence: float | None
    left: int | None
    top: int | None
    width: int | None
    height: int | None
    block_number: int
    paragraph_number: int
    line_number: int


@dataclass(frozen=True, slots=True)
class OCRRecognitionResult:
    text: str
    word_confidences: tuple[WordConfidence, ...]
    mean_confidence: float | None
    word_count: int
    character_count: int
    oem: TesseractOEM
    psm: TesseractPSM
    language: str
    processing_duration: float
    tesseract_config: str
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OCRQualityResult:
    accepted: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IntelligentOCRResult:
    analysis: PageAnalysisResult | None
    recognition: OCRRecognitionResult
    quality: OCRQualityResult
    attempt_count: int
    processing_duration: float


class OCREngineError(RuntimeError):
    """Base class for sanitized OCR-engine failures."""


class TesseractUnavailableError(OCREngineError):
    """Raised when the Tesseract executable cannot be found."""


class OCRLanguageUnavailableError(OCREngineError):
    """Raised when requested trained data is not installed."""


class OCRTimeoutError(OCREngineError):
    """Raised when a Tesseract recognition call exceeds its time limit."""


class OCRRecognitionError(OCREngineError):
    """Raised for other Tesseract recognition failures."""
