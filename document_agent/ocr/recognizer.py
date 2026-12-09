"""Tesseract adapter for page text and word-level confidence."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Mapping

import pytesseract
from PIL import Image

from .config import OCRConfig, TesseractPSM
from .models import (
    OCRLanguageUnavailableError,
    OCRRecognitionError,
    OCRRecognitionResult,
    OCRTimeoutError,
    TesseractUnavailableError,
    WordConfidence,
)
from .preprocessing import ImagePreprocessor


@dataclass(slots=True)
class TesseractRecognizer:
    """Run Tesseract and produce text, word confidences, and execution metadata."""

    config: OCRConfig

    def recognize(
        self,
        image: Image.Image,
        *,
        psm: int | TesseractPSM | None = None,
        timeout_seconds: float | None = None,
    ) -> OCRRecognitionResult:
        """Recognize a page using one pytesseract image_to_data invocation."""
        ImagePreprocessor.validate_image(image)
        selected_psm = self._selected_psm(psm)
        timeout = (
            float(self.config.timeout_seconds)
            if timeout_seconds is None
            else timeout_seconds
        )
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number.")

        started = time.perf_counter()
        tesseract_config = (
            f"--oem {int(self.config.oem)} --psm {int(selected_psm)}"
        )
        try:
            data = pytesseract.image_to_data(
                image,
                lang=self.config.language,
                config=tesseract_config,
                timeout=timeout,
                output_type=pytesseract.Output.DICT,
            )
        except pytesseract.TesseractNotFoundError as error:
            raise TesseractUnavailableError(
                "Tesseract executable was not found. Install Tesseract and ensure "
                "it is available on PATH."
            ) from error
        except pytesseract.TesseractError as error:
            if self._is_language_error(error):
                raise OCRLanguageUnavailableError(
                    "Tesseract could not load the requested language data. "
                    "Install or repair the matching traineddata files, verify them "
                    "with `tesseract --list-langs`, then retry."
                ) from None
            raise OCRRecognitionError(
                f"Tesseract recognition failed ({type(error).__name__})."
            ) from None
        except TimeoutError as error:
            raise OCRTimeoutError(
                f"Tesseract recognition exceeded the {timeout:g}-second timeout."
            ) from error
        except RuntimeError as error:
            if "timeout" in str(error).casefold():
                raise OCRTimeoutError(
                    f"Tesseract recognition exceeded the {timeout:g}-second timeout."
                ) from error
            raise OCRRecognitionError(
                f"Tesseract recognition failed ({type(error).__name__})."
            ) from error
        except (OSError, TypeError, ValueError) as error:
            raise OCRRecognitionError(
                f"Tesseract recognition failed ({type(error).__name__})."
            ) from error

        words, text = self._parse_words(data)
        valid_confidences = [
            word.confidence
            for word in words
            if word.confidence is not None
        ]
        mean_confidence = (
            sum(valid_confidences) / len(valid_confidences)
            if valid_confidences
            else None
        )
        errors: tuple[str, ...] = ()
        if not words:
            errors = ("Tesseract returned no recognized words.",)
        elif self.config.collect_confidence and mean_confidence is None:
            errors = ("Tesseract returned no valid word confidence values.",)
        return OCRRecognitionResult(
            text=text,
            word_confidences=tuple(words),
            mean_confidence=mean_confidence,
            word_count=len(words),
            character_count=len(text),
            oem=self.config.oem,
            psm=selected_psm,
            language=self.config.language,
            processing_duration=time.perf_counter() - started,
            tesseract_config=tesseract_config,
            errors=errors,
        )

    @staticmethod
    def _is_language_error(error: pytesseract.TesseractError) -> bool:
        message = str(error).casefold()
        return (
            "failed loading language" in message
            or "error opening data file" in message
        )

    def _selected_psm(
        self,
        psm: int | TesseractPSM | None,
    ) -> TesseractPSM:
        if psm is None:
            return self.config.psm
        if isinstance(psm, bool):
            raise ValueError(f"Unsupported Tesseract PSM: {psm!r}.")
        try:
            return TesseractPSM(psm)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Unsupported Tesseract PSM: {psm!r}.") from error

    def _parse_words(
        self,
        data: object,
    ) -> tuple[list[WordConfidence], str]:
        if not isinstance(data, Mapping):
            raise OCRRecognitionError("Tesseract returned data in an unexpected format.")
        raw_text = data.get("text")
        if not isinstance(raw_text, (list, tuple)):
            raise OCRRecognitionError("Tesseract output did not contain word text.")
        raw_confidence = data.get("conf", [])
        if not isinstance(raw_confidence, (list, tuple)):
            raw_confidence = []
        words: list[WordConfidence] = []
        line_parts: list[str] = []
        current_line: tuple[int, int, int] | None = None
        current_words: list[str] = []

        for index, raw_word in enumerate(raw_text):
            if not isinstance(raw_word, str) or not raw_word.strip():
                continue
            word = raw_word.strip()
            block_number = self._data_integer(data, "block_num", index, 0)
            paragraph_number = self._data_integer(data, "par_num", index, 0)
            line_number = self._data_integer(data, "line_num", index, 0)
            line_key = (block_number, paragraph_number, line_number)
            if current_line is not None and line_key != current_line:
                line_parts.append(" ".join(current_words))
                current_words = []
            current_line = line_key
            current_words.append(word)

            confidence: float | None = None
            if self.config.collect_confidence and index < len(raw_confidence):
                try:
                    candidate = float(raw_confidence[index])
                except (TypeError, ValueError):
                    candidate = -1.0
                if math.isfinite(candidate) and 0 <= candidate <= 100:
                    confidence = candidate
            words.append(
                WordConfidence(
                    text=word,
                    confidence=confidence,
                    left=self._data_integer(data, "left", index),
                    top=self._data_integer(data, "top", index),
                    width=self._data_integer(data, "width", index),
                    height=self._data_integer(data, "height", index),
                    block_number=block_number,
                    paragraph_number=paragraph_number,
                    line_number=line_number,
                )
            )
        if current_words:
            line_parts.append(" ".join(current_words))
        return words, "\n".join(line_parts)

    @staticmethod
    def _data_integer(
        data: Mapping[str, Any],
        field_name: str,
        index: int,
        default: int | None = None,
    ) -> int | None:
        values = data.get(field_name)
        if not isinstance(values, (list, tuple)) or index >= len(values):
            return default
        try:
            return int(float(values[index]))
        except (TypeError, ValueError, OverflowError):
            return default
