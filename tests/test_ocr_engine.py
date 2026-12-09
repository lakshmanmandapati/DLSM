from dataclasses import replace

import pytest
import pytesseract
from PIL import Image, ImageDraw

from document_agent import ocr as modular_ocr
from document_agent.ocr_engine import (
    DeskewConfig,
    DenoisingConfig,
    DenoisingMethod,
    ImageInversionConfig,
    ImagePreprocessor,
    IntelligentOCREngine,
    OCRLanguageUnavailableError,
    OCRRecognitionError,
    OCRRecognitionResult,
    OCRTimeoutError,
    InversionMode,
    OCRConfig,
    OCRProfileName,
    PageAnalyzer,
    PageLayout,
    QualityEvaluationConfig,
    TesseractOEM,
    TesseractPSM,
    TesseractRecognizer,
    TesseractUnavailableError,
    ThresholdingConfig,
    ThresholdingMethod,
    WordConfidence,
)


def test_modular_package_preserves_legacy_imports() -> None:
    assert modular_ocr.OCRConfig is OCRConfig
    assert modular_ocr.ImagePreprocessor is ImagePreprocessor
    assert modular_ocr.IntelligentOCREngine is IntelligentOCREngine


@pytest.mark.parametrize(
    ("profile", "dpi", "language", "timeout"),
    [
        ("standard", 144, "eng", 30),
        ("high_accuracy", 300, "eng", 60),
        ("scanned_documents", 300, "eng", 60),
        ("tables_academic", 300, "eng", 45),
        ("multilingual", 300, "eng", 60),
        ("fast_processing", 144, "eng", 15),
    ],
)
def test_profiles_have_expected_candidate_defaults(
    profile: str,
    dpi: int,
    language: str,
    timeout: int,
) -> None:
    config = OCRConfig.from_profile(profile)

    assert config.profile.value == profile
    assert config.rendering_dpi == dpi
    assert config.oem == TesseractOEM.LSTM_ONLY
    assert config.psm == TesseractPSM.AUTO
    assert config.language == language
    assert config.timeout_seconds == timeout


def test_all_named_profiles_can_be_loaded() -> None:
    assert {
        profile.value
        for profile in OCRProfileName
        if OCRConfig.from_profile(profile).profile is profile
    } == {
        "standard",
        "high_accuracy",
        "scanned_documents",
        "tables_academic",
        "multilingual",
        "fast_processing",
    }


def test_profile_overrides_create_an_independent_configuration() -> None:
    original = OCRConfig.from_profile("standard")
    overridden = OCRConfig.from_profile(
        "standard",
        rendering_dpi=300,
        language="eng+fra",
        denoising=DenoisingConfig(
            enabled=True,
            method=DenoisingMethod.GAUSSIAN,
            kernel_size=5,
        ),
    )

    assert overridden.rendering_dpi == 300
    assert overridden.language == "eng+fra"
    assert overridden.denoising.enabled
    assert original.rendering_dpi == 144
    assert original.language == "eng"
    assert not original.denoising.enabled


def test_multilingual_profile_accepts_language_override() -> None:
    config = OCRConfig.from_profile("multilingual", language="eng+fra+deu")

    assert config.language == "eng+fra+deu"


@pytest.mark.parametrize("dpi", [0, 71, 1201, True, 144.0])
def test_invalid_dpi_is_rejected(dpi: object) -> None:
    with pytest.raises(ValueError, match="rendering_dpi"):
        OCRConfig(rendering_dpi=dpi)  # type: ignore[arg-type]


@pytest.mark.parametrize("oem", [-1, 4, True, 1.0])
def test_invalid_oem_is_rejected(oem: object) -> None:
    with pytest.raises(ValueError, match="oem"):
        OCRConfig(oem=oem)  # type: ignore[arg-type]


@pytest.mark.parametrize("psm", [-1, 2, 14, True, 3.0])
def test_invalid_psm_is_rejected(psm: object) -> None:
    with pytest.raises(ValueError, match="psm"):
        OCRConfig(psm=psm)  # type: ignore[arg-type]


@pytest.mark.parametrize("timeout", [0, -1, True, 1.5])
def test_invalid_timeout_is_rejected(timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        OCRConfig(timeout_seconds=timeout)  # type: ignore[arg-type]


@pytest.mark.parametrize("retries", [-1, True, 1.5])
def test_invalid_retry_limit_is_rejected(retries: object) -> None:
    with pytest.raises(ValueError, match="max_retries"):
        OCRConfig(max_retries=retries)  # type: ignore[arg-type]


def test_nested_preprocessing_and_quality_settings_are_validated() -> None:
    assert DenoisingConfig(enabled=True).enabled
    assert ThresholdingConfig(
        enabled=True,
        method=ThresholdingMethod.ADAPTIVE,
        block_size=35,
    ).method is ThresholdingMethod.ADAPTIVE
    assert DeskewConfig(enabled=True).enabled
    assert ImageInversionConfig(mode=InversionMode.AUTO).mode is InversionMode.AUTO
    assert QualityEvaluationConfig(minimum_mean_confidence=75).minimum_mean_confidence == 75

    with pytest.raises(ValueError, match="kernel_size"):
        DenoisingConfig(kernel_size=2)
    with pytest.raises(ValueError, match="block_size"):
        ThresholdingConfig(block_size=4)
    with pytest.raises(ValueError, match="max_angle_degrees"):
        DeskewConfig(max_angle_degrees=46)
    with pytest.raises(ValueError, match="threshold"):
        ImageInversionConfig(threshold=256)
    with pytest.raises(ValueError, match="minimum_mean_confidence"):
        QualityEvaluationConfig(minimum_mean_confidence=101)


def test_unknown_profiles_and_overrides_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown OCR profile"):
        OCRConfig.from_profile("unknown")
    with pytest.raises(ValueError, match="Unknown or non-overridable"):
        OCRConfig.from_profile("standard", unsupported_option=True)


def test_engine_wires_default_and_injected_components() -> None:
    config = OCRConfig.from_profile("high_accuracy")
    preprocessor = ImagePreprocessor(config)
    analyzer = PageAnalyzer(config)
    recognizer = TesseractRecognizer(config)

    engine = IntelligentOCREngine(
        config,
        image_preprocessor=preprocessor,
        page_analyzer=analyzer,
        recognizer=recognizer,
    )

    assert engine.config is config
    assert engine.image_preprocessor is preprocessor
    assert engine.page_analyzer is analyzer
    assert engine.recognizer is recognizer


def test_engine_rejects_components_with_mismatched_configuration() -> None:
    with pytest.raises(ValueError, match="must use the engine's OCRConfig"):
        IntelligentOCREngine(
            OCRConfig.from_profile("standard"),
            recognizer=TesseractRecognizer(OCRConfig.from_profile("fast_processing")),
        )


def test_grayscale_conversion_preserves_dimensions_and_handles_color_modes() -> None:
    preprocessor = ImagePreprocessor()
    rgb_image = Image.new("RGB", (7, 5), (255, 0, 0))
    rgba_image = Image.new("RGBA", (7, 5), (0, 0, 0, 0))
    grayscale_image = Image.new("L", (7, 5), 80)

    gray_rgb = preprocessor.to_grayscale(rgb_image)
    gray_rgba = preprocessor.to_grayscale(rgba_image)
    gray_l = preprocessor.to_grayscale(grayscale_image)

    assert gray_rgb.mode == gray_rgba.mode == gray_l.mode == "L"
    assert gray_rgb.size == gray_rgba.size == gray_l.size == (7, 5)
    assert gray_rgba.getpixel((0, 0)) == 255
    assert gray_l.getpixel((0, 0)) == 80
    for result in (gray_rgb, gray_rgba, gray_l, rgb_image, rgba_image, grayscale_image):
        result.close()


def test_otsu_threshold_separates_dark_foreground_from_light_background() -> None:
    image = Image.new("L", (8, 4), 255)
    for x in range(4):
        for y in range(4):
            image.putpixel((x, y), 0)
    preprocessor = ImagePreprocessor()

    threshold = preprocessor.otsu_threshold(image)
    binary = preprocessor.apply_otsu_threshold(image)

    assert threshold == 0
    assert binary.mode == "L"
    assert binary.getpixel((0, 0)) == 0
    assert binary.getpixel((7, 0)) == 255
    image.close()
    binary.close()


def test_sauvola_threshold_handles_uneven_background_and_small_images() -> None:
    image = Image.new("L", (17, 9))
    for y in range(image.height):
        for x in range(image.width):
            image.putpixel((x, y), 170 + x * 4)
    draw = ImageDraw.Draw(image)
    draw.rectangle((7, 2, 9, 6), fill=25)
    preprocessor = ImagePreprocessor(
        OCRConfig.from_profile(
            "standard",
            thresholding=ThresholdingConfig(
                enabled=True,
                method=ThresholdingMethod.ADAPTIVE,
                block_size=5,
            ),
        )
    )
    tiny_image = Image.new("L", (2, 2), 230)

    result = preprocessor.apply_sauvola_threshold(image)
    tiny_result = preprocessor.apply_sauvola_threshold(tiny_image)

    assert result.mode == tiny_result.mode == "L"
    assert result.size == image.size
    assert tiny_result.size == tiny_image.size
    assert set(result.get_flattened_data()) <= {0, 255}
    assert result.getpixel((8, 4)) == 0
    assert set(tiny_result.get_flattened_data()) == {255}
    image.close()
    tiny_image.close()
    result.close()
    tiny_result.close()


def test_denoising_removes_speckle_without_erasing_thick_text() -> None:
    image = Image.new("RGB", (9, 9), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 3, 5, 5), fill="black")
    image.putpixel((0, 0), (0, 0, 0))
    preprocessor = ImagePreprocessor(
        OCRConfig.from_profile(
            "standard",
            denoising=DenoisingConfig(enabled=True, kernel_size=3),
        )
    )

    denoised = preprocessor.denoise(image)

    assert denoised.mode == "L"
    assert denoised.size == image.size
    assert denoised.getpixel((0, 0)) == 255
    assert denoised.getpixel((4, 4)) == 0
    image.close()
    denoised.close()


def test_deskew_estimates_and_corrects_rotation_with_bounded_dimensions() -> None:
    image = Image.new("L", (220, 140), 255)
    draw = ImageDraw.Draw(image)
    for y in (22, 42, 62, 82, 102):
        draw.rectangle((20, y, 195, y + 3), fill=0)
    rotated = image.rotate(3, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=255)
    preprocessor = ImagePreprocessor(
        OCRConfig.from_profile(
            "standard",
            deskew=DeskewConfig(
                enabled=True,
                max_angle_degrees=6,
                angle_step_degrees=0.5,
            ),
        )
    )

    angle = preprocessor.estimate_skew_angle(rotated)
    corrected = preprocessor.deskew(rotated)

    assert angle != 0
    assert abs(angle + 3) <= 1
    assert corrected.size == rotated.size == image.size
    assert corrected.mode == "L"
    image.close()
    rotated.close()
    corrected.close()


def test_inversion_auto_detects_dark_borders_and_leaves_light_pages_alone() -> None:
    config = OCRConfig.from_profile(
        "standard",
        inversion=ImageInversionConfig(mode=InversionMode.AUTO, threshold=127),
    )
    preprocessor = ImagePreprocessor(config)
    dark_page = Image.new("L", (20, 12), 30)
    ImageDraw.Draw(dark_page).rectangle((7, 4, 12, 8), fill=230)
    light_page = Image.new("L", (20, 12), 240)
    ImageDraw.Draw(light_page).rectangle((7, 4, 12, 8), fill=20)

    inverted = preprocessor.apply_inversion(dark_page)
    unchanged = preprocessor.apply_inversion(light_page)

    assert preprocessor.needs_inversion(dark_page)
    assert not preprocessor.needs_inversion(light_page)
    assert inverted.getpixel((0, 0)) == 225
    assert unchanged.getpixel((0, 0)) == 240
    assert dark_page.getpixel((0, 0)) == 30
    dark_page.close()
    light_page.close()
    inverted.close()
    unchanged.close()


def test_pipeline_applies_configured_operations_and_returns_l_mode() -> None:
    image = Image.new("RGB", (32, 24), (230, 230, 230))
    ImageDraw.Draw(image).rectangle((8, 7, 23, 16), fill=(20, 20, 20))
    original_bytes = image.tobytes()
    config = OCRConfig.from_profile(
        "standard",
        denoising=DenoisingConfig(enabled=True),
        thresholding=ThresholdingConfig(
            enabled=True,
            method=ThresholdingMethod.ADAPTIVE,
            block_size=5,
        ),
        deskew=DeskewConfig(
            enabled=True,
            max_angle_degrees=2,
            angle_step_degrees=1,
        ),
        inversion=ImageInversionConfig(mode=InversionMode.AUTO),
    )

    processed = ImagePreprocessor(config).preprocess(image)
    unprocessed = ImagePreprocessor(OCRConfig()).preprocess(image)

    assert processed.mode == "L"
    assert processed.size == image.size
    assert set(processed.get_flattened_data()) <= {0, 255}
    assert unprocessed.mode == "L"
    assert unprocessed.size == image.size
    assert set(unprocessed.get_flattened_data()) == {20, 230}
    assert image.tobytes() == original_bytes
    image.close()
    processed.close()
    unprocessed.close()


def test_preprocessing_operations_do_not_modify_the_source_image() -> None:
    image = Image.new("RGB", (15, 11), "white")
    ImageDraw.Draw(image).rectangle((5, 3, 9, 7), fill="black")
    original_bytes = image.tobytes()
    preprocessor = ImagePreprocessor(
        OCRConfig.from_profile(
            "standard",
            denoising=DenoisingConfig(enabled=True),
            inversion=ImageInversionConfig(mode=InversionMode.ALWAYS),
        )
    )
    outputs = [
        preprocessor.to_grayscale(image),
        preprocessor.apply_otsu_threshold(image),
        preprocessor.apply_sauvola_threshold(image, block_size=3),
        preprocessor.denoise(image),
        preprocessor.deskew(image),
        preprocessor.invert(image),
        preprocessor.preprocess(image),
    ]

    assert image.tobytes() == original_bytes
    for output in outputs:
        output.close()
    image.close()


def test_invalid_and_closed_images_raise_clear_errors() -> None:
    preprocessor = ImagePreprocessor()
    with pytest.raises(TypeError, match="Pillow Image.Image"):
        preprocessor.to_grayscale("not an image")  # type: ignore[arg-type]

    closed_image = Image.new("L", (3, 3), 255)
    closed_image.close()
    with pytest.raises(ValueError, match="open and contain readable pixel data"):
        preprocessor.validate_image(closed_image)


def test_zero_sized_pillow_images_are_rejected() -> None:
    class EmptyImage(Image.Image):
        @property
        def size(self) -> tuple[int, int]:
            return (0, 0)

        def load(self) -> None:
            return None

    with pytest.raises(ValueError, match="dimensions must both be greater than zero"):
        ImagePreprocessor.validate_image(EmptyImage())


def test_tiny_images_are_valid_for_grayscale_and_adaptive_thresholding() -> None:
    image = Image.new("RGB", (1, 1), (80, 80, 80))
    preprocessor = ImagePreprocessor(
        OCRConfig.from_profile(
            "standard",
            thresholding=ThresholdingConfig(
                enabled=True,
                method=ThresholdingMethod.ADAPTIVE,
                block_size=31,
            ),
        )
    )

    grayscale = preprocessor.to_grayscale(image)
    processed = preprocessor.preprocess(image)

    assert grayscale.size == processed.size == (1, 1)
    assert grayscale.mode == processed.mode == "L"
    image.close()
    grayscale.close()
    processed.close()


def _text_page() -> Image.Image:
    image = Image.new("L", (320, 420), 255)
    draw = ImageDraw.Draw(image)
    for y in range(50, 250, 22):
        draw.rectangle((38, y, 275, y + 5), fill=0)
    return image


def _recognition(
    text: str,
    *,
    confidence: float | None = None,
    psm: TesseractPSM = TesseractPSM.AUTO,
) -> OCRRecognitionResult:
    words = text.split()
    word_confidences = tuple(
        WordConfidence(
            text=word,
            confidence=confidence,
            left=None,
            top=None,
            width=None,
            height=None,
            block_number=1,
            paragraph_number=1,
            line_number=1,
        )
        for word in words
    )
    return OCRRecognitionResult(
        text=text,
        word_confidences=word_confidences,
        mean_confidence=confidence,
        word_count=len(words),
        character_count=len(text),
        oem=TesseractOEM.LSTM_ONLY,
        psm=psm,
        language="eng",
        processing_duration=0.01,
        tesseract_config=f"--oem 1 --psm {int(psm)}",
    )


class _StubRecognizer(TesseractRecognizer):
    def __init__(
        self,
        config: OCRConfig,
        outcomes: list[OCRRecognitionResult | Exception],
    ) -> None:
        super().__init__(config)
        self.outcomes = outcomes
        self.calls: list[tuple[TesseractPSM, float | None]] = []

    def recognize(
        self,
        _image: Image.Image,
        *,
        psm: int | TesseractPSM | None = None,
        timeout_seconds: float | None = None,
    ) -> OCRRecognitionResult:
        selected_psm = TesseractPSM(psm) if psm is not None else self.config.psm
        self.calls.append((selected_psm, timeout_seconds))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return replace(
            outcome,
            psm=selected_psm,
            tesseract_config=(
                f"--oem {int(self.config.oem)} --psm {int(selected_psm)}"
            ),
        )


def test_page_analyzer_detects_blank_pages_and_reports_dimensions() -> None:
    blank = Image.new("RGB", (240, 300), "white")

    result = PageAnalyzer(OCRConfig()).analyze(blank)

    assert result.is_blank
    assert result.layout is PageLayout.BLANK
    assert result.image_width == 240
    assert result.image_height == 300
    assert "Page appears blank or has no measurable contrast." in result.warnings
    blank.close()


def test_page_analyzer_keeps_low_density_structured_text_as_sparse() -> None:
    image = Image.new("L", (500, 500), 255)
    ImageDraw.Draw(image).rectangle((100, 249, 159, 250), fill=0)

    result = PageAnalyzer(OCRConfig()).analyze(image)

    assert result.foreground_density < 0.0005
    assert not result.is_blank
    assert result.layout is PageLayout.SPARSE
    assert result.recommended_psm is TesseractPSM.SPARSE_TEXT
    image.close()


def test_page_analyzer_measures_text_like_layout_and_recommends_psm() -> None:
    image = _text_page()

    result = PageAnalyzer(OCRConfig()).analyze(image)

    assert not result.is_blank
    assert result.estimated_line_count >= 5
    assert result.layout in {PageLayout.SINGLE_COLUMN, PageLayout.SINGLE_BLOCK}
    assert result.recommended_psm in {
        TesseractPSM.SINGLE_COLUMN,
        TesseractPSM.SINGLE_BLOCK,
    }
    image.close()


def test_page_analyzer_warns_on_low_contrast_and_sparse_content() -> None:
    low_contrast = Image.new("L", (240, 300), 220)
    draw = ImageDraw.Draw(low_contrast)
    draw.rectangle((50, 80, 190, 84), fill=210)
    sparse = Image.new("L", (240, 300), 255)
    ImageDraw.Draw(sparse).rectangle((90, 100, 145, 105), fill=0)

    low_contrast_result = PageAnalyzer(OCRConfig()).analyze(low_contrast)
    sparse_result = PageAnalyzer(OCRConfig()).analyze(sparse)

    assert low_contrast_result.contrast < 12
    assert "Page contrast is low." in low_contrast_result.warnings
    assert sparse_result.layout is PageLayout.SPARSE
    assert sparse_result.recommended_psm is TesseractPSM.SPARSE_TEXT
    low_contrast.close()
    sparse.close()


def test_page_analyzer_uses_conservative_psm_when_layout_confidence_is_low() -> None:
    image = _text_page()
    config = OCRConfig(
        quality_evaluation=QualityEvaluationConfig(
            minimum_layout_confidence=0.95
        )
    )

    result = PageAnalyzer(config).analyze(image)

    assert result.recommended_psm is TesseractPSM.AUTO
    assert any("Layout confidence is low" in warning for warning in result.warnings)
    image.close()


def _tesseract_data() -> dict[str, list[object]]:
    return {
        "text": ["", "Hello", "world", "again"],
        "conf": ["-1", "95", "invalid", "85"],
        "left": [0, 10, 52, 0],
        "top": [0, 20, 20, 40],
        "width": [0, 35, 40, 32],
        "height": [0, 12, 12, 13],
        "block_num": [0, 1, 1, 1],
        "par_num": [0, 1, 1, 1],
        "line_num": [0, 1, 1, 2],
    }


def test_tesseract_recognizer_extracts_text_confidence_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = OCRConfig(language="eng+fra", collect_confidence=True)
    recognizer = TesseractRecognizer(config)
    calls: list[dict[str, object]] = []

    def image_to_data(_image: Image.Image, **kwargs: object) -> dict[str, list[object]]:
        calls.append(kwargs)
        return _tesseract_data()

    monkeypatch.setattr(pytesseract, "image_to_data", image_to_data)
    image = Image.new("L", (100, 50), 255)

    result = recognizer.recognize(image, psm=TesseractPSM.SINGLE_BLOCK)

    assert result.text == "Hello world\nagain"
    assert result.word_count == 3
    assert result.character_count == len(result.text)
    assert [word.confidence for word in result.word_confidences] == [95, None, 85]
    assert result.mean_confidence == 90
    assert result.oem is TesseractOEM.LSTM_ONLY
    assert result.psm is TesseractPSM.SINGLE_BLOCK
    assert result.language == "eng+fra"
    assert result.processing_duration >= 0
    assert calls[0]["config"] == "--oem 1 --psm 6"
    assert calls[0]["lang"] == "eng+fra"
    assert calls[0]["timeout"] == 30
    assert calls[0]["output_type"] == pytesseract.Output.DICT
    image.close()


def test_tesseract_recognizer_skips_confidence_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda _image, **_kwargs: _tesseract_data(),
    )
    image = Image.new("L", (100, 50), 255)

    result = TesseractRecognizer(OCRConfig()).recognize(image)

    assert result.mean_confidence is None
    assert all(word.confidence is None for word in result.word_confidences)
    image.close()


def test_tesseract_recognizer_translates_timeout_and_engine_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("L", (100, 50), 255)
    recognizer = TesseractRecognizer(OCRConfig())
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda _image, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("Tesseract process timeout")
        ),
    )
    with pytest.raises(OCRTimeoutError, match="timeout"):
        recognizer.recognize(image)

    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda _image, **_kwargs: (_ for _ in ()).throw(
            pytesseract.TesseractNotFoundError()
        ),
    )
    with pytest.raises(TesseractUnavailableError, match="Install Tesseract"):
        recognizer.recognize(image)

    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda _image, **_kwargs: (_ for _ in ()).throw(
            pytesseract.TesseractError(1, "private stderr")
        ),
    )
    with pytest.raises(OCRRecognitionError, match="Tesseract recognition failed") as error:
        recognizer.recognize(image)
    assert "private stderr" not in str(error.value)
    image.close()


def test_tesseract_recognizer_rejects_missing_language_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pytesseract,
        "image_to_data",
        lambda _image, **_kwargs: (_ for _ in ()).throw(
            pytesseract.TesseractError(
                1,
                "Error opening data file /private/path/fra.traineddata; "
                "Failed loading language 'fra'",
            )
        ),
    )
    image = Image.new("L", (100, 50), 255)

    with pytest.raises(OCRLanguageUnavailableError, match="requested language data") as error:
        TesseractRecognizer(OCRConfig(language="eng+fra")).recognize(image)
    assert "/private/path" not in str(error.value)
    image.close()


def test_intelligent_engine_runs_complete_workflow_and_preserves_input() -> None:
    config = OCRConfig(adaptive_psm=True)
    recognizer = _StubRecognizer(config, [_recognition("recognized page")])
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()
    original = image.tobytes()

    result = engine.process(image)

    assert result.analysis is not None
    assert result.recognition.text == "recognized page"
    assert result.quality.accepted
    assert result.attempt_count == 1
    assert result.processing_duration >= 0
    assert recognizer.calls[0][0] == result.analysis.recommended_psm
    assert image.tobytes() == original
    image.close()


def test_intelligent_engine_retries_low_confidence_with_alternative_psm() -> None:
    config = OCRConfig(
        collect_confidence=True,
        quality_evaluation=QualityEvaluationConfig(minimum_mean_confidence=80),
        max_retries=1,
    )
    recognizer = _StubRecognizer(
        config,
        [
            _recognition("uncertain text", confidence=45),
            _recognition("clear text", confidence=92),
        ],
    )
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()

    result = engine.process(image)

    assert result.attempt_count == 2
    assert result.quality.accepted
    assert result.recognition.text == "clear text"
    assert recognizer.calls[0][0] != recognizer.calls[1][0]
    image.close()


def test_intelligent_engine_retries_empty_text_and_preserves_recovery() -> None:
    config = OCRConfig(max_retries=1)
    recognizer = _StubRecognizer(
        config,
        [_recognition(""), _recognition("recovered text")],
    )
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()

    result = engine.process(image)

    assert result.attempt_count == 2
    assert result.recognition.text == "recovered text"
    assert result.quality.accepted
    image.close()


def test_intelligent_engine_does_not_select_alternative_psm_when_disabled() -> None:
    config = OCRConfig(adaptive_psm=False, max_retries=2)
    recognizer = _StubRecognizer(
        config,
        [_recognition("first"), _recognition("unused")],
    )
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()

    result = engine.process(image)

    assert result.attempt_count == 1
    assert len(recognizer.calls) == 1
    assert recognizer.calls[0][0] is config.psm
    image.close()


def test_intelligent_engine_preserves_best_result_and_honors_retry_limit() -> None:
    config = OCRConfig(
        collect_confidence=True,
        quality_evaluation=QualityEvaluationConfig(minimum_mean_confidence=90),
        max_retries=1,
    )
    recognizer = _StubRecognizer(
        config,
        [
            _recognition("better text", confidence=75),
            _recognition("weaker", confidence=55),
            _recognition("unused", confidence=99),
        ],
    )
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()

    result = engine.process(image)

    assert result.attempt_count == 2
    assert len(recognizer.calls) == 2
    assert result.recognition.text == "better text"
    assert result.recognition.mean_confidence == 75
    assert not result.quality.accepted
    image.close()


@pytest.mark.parametrize(
    "error",
    [
        TesseractUnavailableError("missing"),
        OCRLanguageUnavailableError("language"),
        OCRTimeoutError("timeout"),
    ],
)
def test_intelligent_engine_does_not_retry_nonrecoverable_errors(
    error: Exception,
) -> None:
    config = OCRConfig(max_retries=2)
    recognizer = _StubRecognizer(config, [error])
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = _text_page()

    with pytest.raises(type(error)):
        engine.process(image)

    assert len(recognizer.calls) == 1
    image.close()


def test_intelligent_engine_skips_ocr_for_blank_page() -> None:
    config = OCRConfig()
    recognizer = _StubRecognizer(config, [])
    engine = IntelligentOCREngine(config, recognizer=recognizer)
    image = Image.new("L", (200, 300), 255)

    result = engine.process(image)

    assert result.analysis is not None and result.analysis.is_blank
    assert result.attempt_count == 0
    assert result.recognition.text == ""
    assert not result.quality.accepted
    assert not recognizer.calls
    image.close()
