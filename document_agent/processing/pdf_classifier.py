"""Deterministic method selection for inspected PDF page signals."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import unicodedata

from document_agent.ocr.models import PageAnalysisResult


class PDFPageKind(str, Enum):
    DIGITAL = "digital"
    SCANNED = "scanned"
    MIXED = "mixed"
    AMBIGUOUS = "ambiguous"
    BLANK = "blank"
    UNREADABLE = "unreadable"


class PDFExtractionMethod(str, Enum):
    NATIVE = "native"
    INTELLIGENT_OCR = "intelligent_ocr"
    SKIP = "skip"
    FAILURE = "failure"


class PDFPageCertainty(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class PDFPageSignals:
    """Evidence collected for one PDF page before selecting its extractor.

    Coverage values are fractions of page area in the range [0, 1]. Set
    ``image_text_uncovered`` only when page inspection found text-like image
    content that is not represented by the native text layer.
    """

    native_text: str | None = field(default=None, repr=False)
    native_extraction_failed: bool = False
    render_failed: bool = False
    page_rotation: int | None = None
    native_text_block_count: int | None = None
    native_text_coverage: float | None = None
    image_count: int | None = None
    image_coverage: float | None = None
    image_text_uncovered: bool | None = None
    visual_analysis: PageAnalysisResult | None = None

    def __post_init__(self) -> None:
        for name in (
            "native_extraction_failed",
            "render_failed",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if self.image_text_uncovered is not None and not isinstance(
            self.image_text_uncovered, bool
        ):
            raise ValueError("image_text_uncovered must be a boolean or None.")
        for name in ("native_text_block_count", "image_count"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer or None.")
        for name in ("native_text_coverage", "image_coverage"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be between 0 and 1 or None.")
        if self.page_rotation is not None:
            if isinstance(self.page_rotation, bool) or not isinstance(
                self.page_rotation, int
            ):
                raise ValueError("page_rotation must be an integer or None.")
            object.__setattr__(self, "page_rotation", self.page_rotation % 360)

    @property
    def character_count(self) -> int:
        """Return a diagnostic count; it is not an extraction threshold."""
        return len(self.native_text or "")

    @property
    def word_count(self) -> int:
        """Return a diagnostic count; it is not an extraction threshold."""
        return len((self.native_text or "").split())

    @property
    def replacement_character_count(self) -> int:
        return (self.native_text or "").count("\ufffd")

    @property
    def suspicious_control_character_count(self) -> int:
        return sum(
            unicodedata.category(character) in {"Cc", "Cs"}
            and character not in "\r\n\t"
            for character in (self.native_text or "")
        )

    @property
    def has_native_text(self) -> bool:
        return any(
            not character.isspace()
            and character != "\ufffd"
            and unicodedata.category(character) not in {"Cc", "Cs"}
            for character in (self.native_text or "")
        )

    @property
    def native_text_is_credible(self) -> bool:
        return (
            self.has_native_text
            and not self.native_extraction_failed
            and self.replacement_character_count == 0
            and self.suspicious_control_character_count == 0
        )


@dataclass(frozen=True, slots=True)
class PDFPageClassification:
    kind: PDFPageKind
    method: PDFExtractionMethod
    reason_codes: tuple[str, ...]
    certainty: PDFPageCertainty
    signals: PDFPageSignals


class PDFPageClassifier:
    """Select one final extraction method from pre-collected page signals.

    The classifier never renders a page or runs OCR itself. Signal collection
    can use PDF structure and the existing ``PageAnalyzer``; actual extraction
    remains the responsibility of the caller.
    """

    def classify(self, signals: PDFPageSignals) -> PDFPageClassification:
        if not isinstance(signals, PDFPageSignals):
            raise TypeError("signals must be a PDFPageSignals instance.")

        rotation_reason = (
            (f"page_rotation_{signals.page_rotation}",)
            if signals.page_rotation not in (None, 0)
            else ()
        )

        if self._is_confidently_blank(signals):
            return self._result(
                signals,
                PDFPageKind.BLANK,
                PDFExtractionMethod.SKIP,
                ("uniform_blank_render", *rotation_reason),
                PDFPageCertainty.HIGH,
            )

        if signals.image_text_uncovered:
            if signals.render_failed:
                return self._failure(
                    signals,
                    ("uncovered_image_text", "page_render_failed", *rotation_reason),
                )
            kind = (
                PDFPageKind.MIXED
                if signals.native_text_is_credible
                else PDFPageKind.SCANNED
            )
            reason = (
                "native_and_image_text_detected"
                if kind is PDFPageKind.MIXED
                else "image_text_without_credible_native_layer"
            )
            extraction_error_reason = (
                (
                    "native_extraction_failed",
                    "rendered_page_available_for_ocr",
                )
                if signals.native_extraction_failed
                else ()
            )
            return self._result(
                signals,
                kind,
                PDFExtractionMethod.INTELLIGENT_OCR,
                (
                    reason,
                    *extraction_error_reason,
                    "ocr_uses_full_page",
                    *rotation_reason,
                ),
                PDFPageCertainty.HIGH,
            )

        if signals.native_extraction_failed and signals.render_failed:
            return self._failure(
                signals,
                ("native_extraction_failed", "page_render_failed", *rotation_reason),
            )

        image_signal_is_uncertain = signals.image_text_uncovered is None and (
            signals.image_count not in (None, 0)
            or (
                signals.image_count is None
                and (
                    signals.native_text_block_count is not None
                    or signals.visual_analysis is not None
                )
            )
        )
        if signals.native_text_is_credible and image_signal_is_uncertain:
            reason_codes = [
                "image_text_status_unknown",
                "ambiguous_page_routes_to_ocr",
                *rotation_reason,
            ]
            if signals.image_count is None:
                reason_codes.insert(0, "image_count_unknown")
            return self._result(
                signals,
                PDFPageKind.AMBIGUOUS,
                PDFExtractionMethod.INTELLIGENT_OCR,
                tuple(reason_codes),
                PDFPageCertainty.LOW,
            )

        if signals.native_text_is_credible:
            reasons = ["credible_native_text"]
            if signals.image_count not in (None, 0):
                reasons.append("image_presence_did_not_override_native_text")
            if signals.page_rotation not in (None, 0):
                reasons.append("native_text_remains_available_after_rotation")
            return self._result(
                signals,
                PDFPageKind.DIGITAL,
                PDFExtractionMethod.NATIVE,
                (*reasons, *rotation_reason),
                PDFPageCertainty.HIGH,
            )

        if signals.native_extraction_failed:
            if signals.render_failed:
                return self._failure(
                    signals,
                    ("native_extraction_failed", "page_render_failed", *rotation_reason),
                )
            return self._result(
                signals,
                self._non_native_kind(signals),
                PDFExtractionMethod.INTELLIGENT_OCR,
                (
                    "native_extraction_failed",
                    "rendered_page_available_for_ocr",
                    *rotation_reason,
                ),
                PDFPageCertainty.MEDIUM,
            )

        if signals.render_failed:
            return self._failure(
                signals,
                ("no_credible_native_text", "page_render_failed", *rotation_reason),
            )

        if signals.has_native_text:
            return self._result(
                signals,
                PDFPageKind.AMBIGUOUS,
                PDFExtractionMethod.INTELLIGENT_OCR,
                (
                    "native_text_contains_suspicious_characters",
                    "ambiguous_page_routes_to_ocr",
                    *rotation_reason,
                ),
                PDFPageCertainty.LOW,
            )

        if self._has_scan_evidence(signals):
            return self._result(
                signals,
                PDFPageKind.SCANNED,
                PDFExtractionMethod.INTELLIGENT_OCR,
                ("nonblank_page_image_without_native_text", *rotation_reason),
                PDFPageCertainty.MEDIUM,
            )

        reasons = ["native_text_unavailable", "ambiguous_page_routes_to_ocr"]
        if signals.visual_analysis is not None and signals.visual_analysis.is_blank:
            reasons.append("blank_signal_not_strong_enough_to_skip")
        return self._result(
            signals,
            PDFPageKind.AMBIGUOUS,
            PDFExtractionMethod.INTELLIGENT_OCR,
            (*reasons, *rotation_reason),
            PDFPageCertainty.LOW,
        )

    @staticmethod
    def _is_confidently_blank(signals: PDFPageSignals) -> bool:
        analysis = signals.visual_analysis
        return (
            not signals.native_text_is_credible
            and not signals.render_failed
            and analysis is not None
            and analysis.is_blank
            and analysis.luminance_stddev == 0
            and analysis.foreground_density == 0
        )

    @staticmethod
    def _has_scan_evidence(signals: PDFPageSignals) -> bool:
        analysis = signals.visual_analysis
        return (
            signals.image_text_uncovered is True
            or (
                signals.image_count is not None
                and signals.image_count > 0
                and signals.image_coverage is not None
                and signals.image_coverage >= 0.65
                and analysis is not None
                and not analysis.is_blank
                and analysis.estimated_line_count >= 2
            )
        )

    @staticmethod
    def _non_native_kind(signals: PDFPageSignals) -> PDFPageKind:
        if signals.image_text_uncovered:
            return PDFPageKind.SCANNED
        if PDFPageClassifier._has_scan_evidence(signals):
            return PDFPageKind.SCANNED
        return PDFPageKind.AMBIGUOUS

    @staticmethod
    def _failure(
        signals: PDFPageSignals,
        reason_codes: tuple[str, ...],
    ) -> PDFPageClassification:
        return PDFPageClassification(
            kind=PDFPageKind.UNREADABLE,
            method=PDFExtractionMethod.FAILURE,
            reason_codes=reason_codes,
            certainty=PDFPageCertainty.HIGH,
            signals=signals,
        )

    @staticmethod
    def _result(
        signals: PDFPageSignals,
        kind: PDFPageKind,
        method: PDFExtractionMethod,
        reason_codes: tuple[str, ...],
        certainty: PDFPageCertainty,
    ) -> PDFPageClassification:
        return PDFPageClassification(
            kind=kind,
            method=method,
            reason_codes=reason_codes,
            certainty=certainty,
            signals=signals,
        )
