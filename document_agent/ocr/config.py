"""OCR configuration, profiles, and option validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum, IntEnum
import math
import re

MIN_RENDERING_DPI = 72


MAX_RENDERING_DPI = 1200


_LANGUAGE_PATTERN = re.compile(r"[A-Za-z0-9_/-]+")


class OCRProfileName(str, Enum):
    STANDARD = "standard"
    HIGH_ACCURACY = "high_accuracy"
    SCANNED_DOCUMENTS = "scanned_documents"
    TABLES_ACADEMIC = "tables_academic"
    MULTILINGUAL = "multilingual"
    FAST_PROCESSING = "fast_processing"


class TesseractOEM(IntEnum):
    LEGACY_ONLY = 0
    LSTM_ONLY = 1
    LEGACY_AND_LSTM = 2
    DEFAULT = 3


class TesseractPSM(IntEnum):
    OSD_ONLY = 0
    AUTO_WITH_OSD = 1
    AUTO = 3
    SINGLE_COLUMN = 4
    SINGLE_BLOCK_VERTICAL_TEXT = 5
    SINGLE_BLOCK = 6
    SINGLE_LINE = 7
    SINGLE_WORD = 8
    CIRCLE_WORD = 9
    SINGLE_CHARACTER = 10
    SPARSE_TEXT = 11
    SPARSE_TEXT_WITH_OSD = 12
    RAW_LINE = 13


class DenoisingMethod(str, Enum):
    MEDIAN = "median"
    GAUSSIAN = "gaussian"


class ThresholdingMethod(str, Enum):
    OTSU = "otsu"
    ADAPTIVE = "adaptive"


class InversionMode(str, Enum):
    NEVER = "never"
    AUTO = "auto"
    ALWAYS = "always"


class PageLayout(str, Enum):
    BLANK = "blank"
    SPARSE = "sparse"
    SINGLE_BLOCK = "single_block"
    SINGLE_COLUMN = "single_column"
    MULTI_REGION = "multi_region"
    UNKNOWN = "unknown"


def _validate_boolean(value: object, field_name: str) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean.")


def _validate_nonnegative_integer(value: object, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class DenoisingConfig:
    enabled: bool = False
    method: DenoisingMethod = DenoisingMethod.MEDIAN
    kernel_size: int = 3

    def __post_init__(self) -> None:
        _validate_boolean(self.enabled, "denoising.enabled")
        if not isinstance(self.method, DenoisingMethod):
            raise ValueError("denoising.method must be a DenoisingMethod.")
        if (
            isinstance(self.kernel_size, bool)
            or not isinstance(self.kernel_size, int)
            or self.kernel_size < 1
            or self.kernel_size % 2 == 0
        ):
            raise ValueError("denoising.kernel_size must be a positive odd integer.")


@dataclass(frozen=True, slots=True)
class ThresholdingConfig:
    enabled: bool = False
    method: ThresholdingMethod = ThresholdingMethod.OTSU
    block_size: int = 31
    constant: float = 10.0
    sauvola_k: float = 0.2
    sauvola_r: float = 128.0

    def __post_init__(self) -> None:
        _validate_boolean(self.enabled, "thresholding.enabled")
        if not isinstance(self.method, ThresholdingMethod):
            raise ValueError("thresholding.method must be a ThresholdingMethod.")
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 3
            or self.block_size % 2 == 0
        ):
            raise ValueError("thresholding.block_size must be an odd integer of 3 or more.")
        if (
            isinstance(self.constant, bool)
            or not isinstance(self.constant, (int, float))
            or not math.isfinite(self.constant)
        ):
            raise ValueError("thresholding.constant must be a finite number.")
        if (
            isinstance(self.sauvola_k, bool)
            or not isinstance(self.sauvola_k, (int, float))
            or not math.isfinite(self.sauvola_k)
            or not 0 <= self.sauvola_k <= 1
        ):
            raise ValueError("thresholding.sauvola_k must be from 0 to 1.")
        if (
            isinstance(self.sauvola_r, bool)
            or not isinstance(self.sauvola_r, (int, float))
            or not math.isfinite(self.sauvola_r)
            or not 0 < self.sauvola_r <= 255
        ):
            raise ValueError("thresholding.sauvola_r must be greater than 0 and at most 255.")


@dataclass(frozen=True, slots=True)
class DeskewConfig:
    enabled: bool = False
    max_angle_degrees: float = 6.0
    angle_step_degrees: float = 0.5

    def __post_init__(self) -> None:
        _validate_boolean(self.enabled, "deskew.enabled")
        for field_name, value in (
            ("deskew.max_angle_degrees", self.max_angle_degrees),
            ("deskew.angle_step_degrees", self.angle_step_degrees),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{field_name} must be a positive finite number.")
        if self.max_angle_degrees > 45:
            raise ValueError("deskew.max_angle_degrees must not exceed 45.")
        if self.angle_step_degrees > self.max_angle_degrees:
            raise ValueError(
                "deskew.angle_step_degrees must not exceed max_angle_degrees."
            )


@dataclass(frozen=True, slots=True)
class ImageInversionConfig:
    mode: InversionMode = InversionMode.NEVER
    threshold: int = 127

    def __post_init__(self) -> None:
        if not isinstance(self.mode, InversionMode):
            raise ValueError("inversion.mode must be an InversionMode.")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, int)
            or not 0 <= self.threshold <= 255
        ):
            raise ValueError("inversion.threshold must be an integer from 0 to 255.")


@dataclass(frozen=True, slots=True)
class QualityEvaluationConfig:
    enabled: bool = True
    minimum_mean_confidence: float = 50.0
    minimum_text_characters: int = 1
    minimum_text_words: int = 1
    minimum_page_contrast: float = 12.0
    blank_page_max_foreground_density: float = 0.0005
    minimum_layout_confidence: float = 0.65
    maximum_isolated_pixel_ratio: float = 0.25

    def __post_init__(self) -> None:
        _validate_boolean(self.enabled, "quality_evaluation.enabled")
        if (
            isinstance(self.minimum_mean_confidence, bool)
            or not isinstance(self.minimum_mean_confidence, (int, float))
            or not math.isfinite(self.minimum_mean_confidence)
            or not 0 <= self.minimum_mean_confidence <= 100
        ):
            raise ValueError(
                "quality_evaluation.minimum_mean_confidence must be from 0 to 100."
            )
        _validate_nonnegative_integer(
            self.minimum_text_characters,
            "quality_evaluation.minimum_text_characters",
        )
        _validate_nonnegative_integer(
            self.minimum_text_words,
            "quality_evaluation.minimum_text_words",
        )
        if (
            isinstance(self.minimum_page_contrast, bool)
            or not isinstance(self.minimum_page_contrast, (int, float))
            or not math.isfinite(self.minimum_page_contrast)
            or not 0 <= self.minimum_page_contrast <= 255
        ):
            raise ValueError(
                "quality_evaluation.minimum_page_contrast must be from 0 to 255."
            )
        for field_name, value in (
            (
                "quality_evaluation.blank_page_max_foreground_density",
                self.blank_page_max_foreground_density,
            ),
            (
                "quality_evaluation.minimum_layout_confidence",
                self.minimum_layout_confidence,
            ),
            (
                "quality_evaluation.maximum_isolated_pixel_ratio",
                self.maximum_isolated_pixel_ratio,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{field_name} must be from 0 to 1.")


@dataclass(frozen=True, slots=True)
class OCRConfig:
    profile: OCRProfileName = OCRProfileName.STANDARD
    rendering_dpi: int = 144
    oem: TesseractOEM = TesseractOEM.LSTM_ONLY
    psm: TesseractPSM = TesseractPSM.AUTO
    language: str = "eng"
    timeout_seconds: int = 30
    denoising: DenoisingConfig = field(default_factory=DenoisingConfig)
    thresholding: ThresholdingConfig = field(default_factory=ThresholdingConfig)
    deskew: DeskewConfig = field(default_factory=DeskewConfig)
    inversion: ImageInversionConfig = field(default_factory=ImageInversionConfig)
    collect_confidence: bool = False
    adaptive_psm: bool = True
    quality_evaluation: QualityEvaluationConfig = field(
        default_factory=QualityEvaluationConfig
    )
    max_retries: int = 1

    def __post_init__(self) -> None:
        try:
            profile = OCRProfileName(self.profile)
        except (TypeError, ValueError) as error:
            valid_profiles = ", ".join(item.value for item in OCRProfileName)
            raise ValueError(
                f"Unknown OCR profile {self.profile!r}; choose from {valid_profiles}."
            ) from error
        object.__setattr__(self, "profile", profile)

        if (
            isinstance(self.rendering_dpi, bool)
            or not isinstance(self.rendering_dpi, int)
            or not MIN_RENDERING_DPI <= self.rendering_dpi <= MAX_RENDERING_DPI
        ):
            raise ValueError(
                "rendering_dpi must be an integer from "
                f"{MIN_RENDERING_DPI} to {MAX_RENDERING_DPI}."
            )
        if isinstance(self.oem, bool) or not isinstance(self.oem, int):
            raise ValueError("oem must be a valid Tesseract OEM integer from 0 to 3.")
        try:
            object.__setattr__(self, "oem", TesseractOEM(self.oem))
        except ValueError as error:
            raise ValueError(
                "oem must be a valid Tesseract OEM integer from 0 to 3."
            ) from error
        if isinstance(self.psm, bool) or not isinstance(self.psm, int):
            raise ValueError("psm must be a supported Tesseract PSM integer.")
        try:
            object.__setattr__(self, "psm", TesseractPSM(self.psm))
        except ValueError as error:
            raise ValueError(
                "psm must be a supported Tesseract PSM integer from 0 to 13; 2 is unsupported."
            ) from error

        if (
            not isinstance(self.language, str)
            or not self.language
            or any(
                not _LANGUAGE_PATTERN.fullmatch(language_code)
                for language_code in self.language.split("+")
            )
        ):
            raise ValueError(
                "language must contain one or more Tesseract language codes "
                "separated by '+'."
            )
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, int)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive integer.")
        _validate_boolean(self.collect_confidence, "collect_confidence")
        _validate_boolean(self.adaptive_psm, "adaptive_psm")
        _validate_nonnegative_integer(self.max_retries, "max_retries")
        for field_name, config_type in (
            ("denoising", DenoisingConfig),
            ("thresholding", ThresholdingConfig),
            ("deskew", DeskewConfig),
            ("inversion", ImageInversionConfig),
            ("quality_evaluation", QualityEvaluationConfig),
        ):
            if not isinstance(getattr(self, field_name), config_type):
                raise ValueError(f"{field_name} must be a {config_type.__name__}.")

    @classmethod
    def from_profile(
        cls,
        profile: OCRProfileName | str,
        **overrides: object,
    ) -> OCRConfig:
        """Create an independent immutable configuration from a named profile."""
        try:
            profile_name = OCRProfileName(profile)
        except (TypeError, ValueError) as error:
            valid_profiles = ", ".join(item.value for item in OCRProfileName)
            raise ValueError(
                f"Unknown OCR profile {profile!r}; choose from {valid_profiles}."
            ) from error

        defaults = {
            OCRProfileName.STANDARD: cls(profile=profile_name),
            OCRProfileName.HIGH_ACCURACY: cls(
                profile=profile_name,
                rendering_dpi=300,
                timeout_seconds=60,
                denoising=DenoisingConfig(enabled=True),
                thresholding=ThresholdingConfig(enabled=True),
                deskew=DeskewConfig(enabled=True),
                inversion=ImageInversionConfig(mode=InversionMode.AUTO),
                collect_confidence=True,
                quality_evaluation=QualityEvaluationConfig(
                    minimum_mean_confidence=60.0
                ),
                max_retries=2,
            ),
            OCRProfileName.SCANNED_DOCUMENTS: cls(
                profile=profile_name,
                rendering_dpi=300,
                timeout_seconds=60,
                denoising=DenoisingConfig(enabled=True),
                thresholding=ThresholdingConfig(enabled=True),
                deskew=DeskewConfig(enabled=True),
                inversion=ImageInversionConfig(mode=InversionMode.AUTO),
                collect_confidence=True,
                quality_evaluation=QualityEvaluationConfig(
                    minimum_mean_confidence=55.0
                ),
                max_retries=2,
            ),
            OCRProfileName.TABLES_ACADEMIC: cls(
                profile=profile_name,
                rendering_dpi=300,
                timeout_seconds=45,
                deskew=DeskewConfig(enabled=True),
                inversion=ImageInversionConfig(mode=InversionMode.AUTO),
                collect_confidence=True,
                max_retries=1,
            ),
            OCRProfileName.MULTILINGUAL: cls(
                profile=profile_name,
                rendering_dpi=300,
                timeout_seconds=60,
                deskew=DeskewConfig(enabled=True),
                collect_confidence=True,
                max_retries=1,
            ),
            OCRProfileName.FAST_PROCESSING: cls(
                profile=profile_name,
                timeout_seconds=15,
                adaptive_psm=False,
                collect_confidence=False,
                quality_evaluation=QualityEvaluationConfig(enabled=False),
                max_retries=0,
            ),
        }
        config = defaults[profile_name]

        allowed_overrides = {
            item.name for item in fields(cls) if item.name != "profile"
        }
        invalid_overrides = set(overrides) - allowed_overrides
        if invalid_overrides:
            names = ", ".join(sorted(invalid_overrides))
            raise ValueError(f"Unknown or non-overridable OCR setting(s): {names}.")
        return replace(config, **overrides)
