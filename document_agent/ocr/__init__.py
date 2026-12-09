"""Reusable OCR configuration, image processing, and recognition components."""

from .config import (
    MIN_RENDERING_DPI,
    MAX_RENDERING_DPI,
    OCRProfileName,
    TesseractOEM,
    TesseractPSM,
    DenoisingMethod,
    ThresholdingMethod,
    InversionMode,
    PageLayout,
    DenoisingConfig,
    ThresholdingConfig,
    DeskewConfig,
    ImageInversionConfig,
    QualityEvaluationConfig,
    OCRConfig,
)

from .preprocessing import (
    MAX_DESKEW_WIDTH,
    ImagePreprocessor,
)

from .models import (
    PageAnalysisResult,
    WordConfidence,
    OCRRecognitionResult,
    OCRQualityResult,
    IntelligentOCRResult,
    OCREngineError,
    TesseractUnavailableError,
    OCRLanguageUnavailableError,
    OCRTimeoutError,
    OCRRecognitionError,
)

from .analysis import (
    PageAnalyzer,
)

from .recognizer import (
    TesseractRecognizer,
)

from .engine import (
    IntelligentOCREngine,
)

__all__ = [
    "MIN_RENDERING_DPI",
    "MAX_RENDERING_DPI",
    "OCRProfileName",
    "TesseractOEM",
    "TesseractPSM",
    "DenoisingMethod",
    "ThresholdingMethod",
    "InversionMode",
    "PageLayout",
    "DenoisingConfig",
    "ThresholdingConfig",
    "DeskewConfig",
    "ImageInversionConfig",
    "QualityEvaluationConfig",
    "OCRConfig",
    "MAX_DESKEW_WIDTH",
    "ImagePreprocessor",
    "PageAnalysisResult",
    "WordConfidence",
    "OCRRecognitionResult",
    "OCRQualityResult",
    "IntelligentOCRResult",
    "OCREngineError",
    "TesseractUnavailableError",
    "OCRLanguageUnavailableError",
    "OCRTimeoutError",
    "OCRRecognitionError",
    "PageAnalyzer",
    "TesseractRecognizer",
    "IntelligentOCREngine",
]
