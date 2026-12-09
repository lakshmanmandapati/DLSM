"""OCR workflow orchestration, quality checks, and bounded retries."""

from __future__ import annotations

from dataclasses import replace
import time

from PIL import Image

from .analysis import PageAnalyzer
from .config import OCRConfig, TesseractPSM
from .models import (
    IntelligentOCRResult,
    OCRQualityResult,
    OCRRecognitionError,
    OCRRecognitionResult,
    OCREngineError,
    OCRLanguageUnavailableError,
    OCRTimeoutError,
    PageAnalysisResult,
    TesseractUnavailableError,
)
from .preprocessing import ImagePreprocessor
from .recognizer import TesseractRecognizer

class IntelligentOCREngine:
    """Coordinate analysis, preprocessing, recognition, and bounded retries."""

    _ALTERNATIVE_PSMS = (
        TesseractPSM.AUTO,
        TesseractPSM.SINGLE_COLUMN,
        TesseractPSM.SINGLE_BLOCK,
        TesseractPSM.SPARSE_TEXT,
    )

    def __init__(
        self,
        config: OCRConfig | None = None,
        *,
        image_preprocessor: ImagePreprocessor | None = None,
        page_analyzer: PageAnalyzer | None = None,
        recognizer: TesseractRecognizer | None = None,
    ) -> None:
        self.config = (
            config if config is not None else OCRConfig.from_profile("standard")
        )
        self.image_preprocessor = (
            image_preprocessor
            if image_preprocessor is not None
            else ImagePreprocessor(self.config)
        )
        self.page_analyzer = (
            page_analyzer
            if page_analyzer is not None
            else PageAnalyzer(self.config, self.image_preprocessor)
        )
        self.recognizer = (
            recognizer
            if recognizer is not None
            else TesseractRecognizer(self.config)
        )
        for component in (
            self.image_preprocessor,
            self.page_analyzer,
            self.recognizer,
        ):
            if component.config != self.config:
                raise ValueError(
                    "Injected OCR components must use the engine's OCRConfig."
                )

    def process(self, image: Image.Image) -> IntelligentOCRResult:
        """Analyze and OCR an image, preserving the best result within its budget."""
        started = time.perf_counter()
        ImagePreprocessor.validate_image(image)
        analysis = None
        if self.config.adaptive_psm or self.config.quality_evaluation.enabled:
            analysis = self.page_analyzer.analyze(image)
        if analysis is not None and analysis.is_blank:
            recognition = self._empty_result(
                analysis.recommended_psm,
                "Page appears blank; OCR was skipped.",
            )
            quality = self._evaluate_quality(recognition, analysis)
            return IntelligentOCRResult(
                analysis=analysis,
                recognition=recognition,
                quality=quality,
                attempt_count=0,
                processing_duration=time.perf_counter() - started,
            )

        processed = self.image_preprocessor.preprocess(image)
        try:
            initial_psm = self.config.psm
            if (
                self.config.adaptive_psm
                and analysis is not None
                and analysis.layout_confidence
                >= self.config.quality_evaluation.minimum_layout_confidence
            ):
                initial_psm = analysis.recommended_psm
            psm_candidates = (
                self._psm_candidates(initial_psm)
                if self.config.adaptive_psm
                else (initial_psm,)
            )
            recognition_deadline = time.monotonic() + self.config.timeout_seconds
            errors: list[str] = []
            best: tuple[OCRRecognitionResult, OCRQualityResult] | None = None
            attempts = 0
            max_attempts = min(
                self.config.max_retries + 1,
                len(psm_candidates),
            )

            for selected_psm in psm_candidates[:max_attempts]:
                remaining = recognition_deadline - time.monotonic()
                if remaining <= 0:
                    errors.append("OCR recognition time budget was exhausted.")
                    break
                attempts += 1
                try:
                    recognition = self.recognizer.recognize(
                        processed,
                        psm=selected_psm,
                        timeout_seconds=min(
                            float(self.config.timeout_seconds),
                            remaining,
                        ),
                    )
                except OCREngineError as error:
                    errors.append(str(error))
                    if isinstance(
                        error,
                        (
                            TesseractUnavailableError,
                            OCRLanguageUnavailableError,
                            OCRTimeoutError,
                        ),
                    ):
                        if best is None:
                            raise
                        break
                    continue

                quality = self._evaluate_quality(recognition, analysis)
                if best is None or self._result_rank(recognition, quality) > self._result_rank(
                    best[0], best[1]
                ):
                    best = (recognition, quality)
                if quality.accepted:
                    break

            if best is None:
                if errors:
                    raise OCRRecognitionError(errors[-1])
                raise OCRRecognitionError("No OCR configuration could be attempted.")

            recognition, quality = best
            if errors:
                recognition = replace(
                    recognition,
                    errors=(*recognition.errors, *errors),
                )
            return IntelligentOCRResult(
                analysis=analysis,
                recognition=recognition,
                quality=quality,
                attempt_count=attempts,
                processing_duration=time.perf_counter() - started,
            )
        finally:
            processed.close()

    def _evaluate_quality(
        self,
        recognition: OCRRecognitionResult,
        analysis: PageAnalysisResult | None,
    ) -> OCRQualityResult:
        if not self.config.quality_evaluation.enabled:
            return OCRQualityResult(accepted=bool(recognition.text.strip()))

        settings = self.config.quality_evaluation
        warnings = list(analysis.warnings if analysis is not None else ())
        accepted = True
        if analysis is not None and analysis.is_blank:
            accepted = False
            if "Page appears blank; OCR was skipped." not in warnings:
                warnings.append("Page appears blank.")
        if len(recognition.text.strip()) < settings.minimum_text_characters:
            accepted = False
            warnings.append("Recognized text is empty or shorter than configured.")
        if recognition.word_count < settings.minimum_text_words:
            accepted = False
            warnings.append("Recognized word count is below the configured minimum.")
        if self.config.collect_confidence:
            if recognition.mean_confidence is None:
                accepted = False
                warnings.append("No valid word-level confidence was available.")
            elif recognition.mean_confidence < settings.minimum_mean_confidence:
                accepted = False
                warnings.append("Mean word confidence is below the configured threshold.")
        return OCRQualityResult(
            accepted=accepted,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    def _psm_candidates(self, initial: TesseractPSM) -> tuple[TesseractPSM, ...]:
        candidates = [initial]
        for psm in self._ALTERNATIVE_PSMS:
            if psm not in candidates:
                candidates.append(psm)
        return tuple(candidates)

    @staticmethod
    def _result_rank(
        recognition: OCRRecognitionResult,
        quality: OCRQualityResult,
    ) -> tuple[bool, bool, float, int, int]:
        return (
            quality.accepted,
            bool(recognition.text.strip()),
            recognition.mean_confidence
            if recognition.mean_confidence is not None
            else -1.0,
            recognition.word_count,
            recognition.character_count,
        )

    def _empty_result(
        self,
        psm: TesseractPSM,
        error: str,
    ) -> OCRRecognitionResult:
        return OCRRecognitionResult(
            text="",
            word_confidences=(),
            mean_confidence=None,
            word_count=0,
            character_count=0,
            oem=self.config.oem,
            psm=psm,
            language=self.config.language,
            processing_duration=0.0,
            tesseract_config=(
                f"--oem {int(self.config.oem)} --psm {int(psm)}"
            ),
            errors=(error,),
        )
