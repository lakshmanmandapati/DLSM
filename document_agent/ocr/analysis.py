"""Page-quality metrics and layout estimates for OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping

from PIL import Image

from .config import InversionMode, OCRConfig, PageLayout, TesseractPSM
from .models import PageAnalysisResult
from .preprocessing import ImagePreprocessor

@dataclass(frozen=True, slots=True)
class PageAnalyzer:
    """Estimate page quality and broad layout characteristics from pixels."""

    config: OCRConfig
    image_preprocessor: ImagePreprocessor | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        preprocessor = self.image_preprocessor
        if preprocessor is None:
            object.__setattr__(
                self,
                "image_preprocessor",
                ImagePreprocessor(self.config),
            )
        elif preprocessor.config != self.config:
            raise ValueError("PageAnalyzer and ImagePreprocessor configs must match.")

    def analyze(self, image: Image.Image) -> PageAnalysisResult:
        """Return image quality metrics and a conservative layout/PSM estimate."""
        preprocessor = self.image_preprocessor
        if preprocessor is None:
            preprocessor = ImagePreprocessor(self.config)
        if self.config.inversion.mode is InversionMode.NEVER:
            grayscale = preprocessor.to_grayscale(image)
        else:
            grayscale = preprocessor.apply_inversion(image)

        try:
            width, height = grayscale.size
            histogram = grayscale.histogram()
            pixel_count = width * height
            weighted_sum = sum(value * count for value, count in enumerate(histogram))
            mean_luminance = weighted_sum / pixel_count
            variance = max(
                0.0,
                sum(
                    (value - mean_luminance) ** 2 * count
                    for value, count in enumerate(histogram)
                )
                / pixel_count,
            )
            luminance_stddev = math.sqrt(variance)
            p05 = self._histogram_percentile(histogram, pixel_count, 0.05)
            p95 = self._histogram_percentile(histogram, pixel_count, 0.95)
            contrast = max(p95 - p05, 2 * luminance_stddev)
            threshold = ImagePreprocessor._otsu_threshold_from_histogram(histogram)
            foreground_count = sum(histogram[: threshold + 1])
            foreground_density = foreground_count / pixel_count
            low_signal = (
                foreground_density
                <= self.config.quality_evaluation.blank_page_max_foreground_density
                and luminance_stddev
                < self.config.quality_evaluation.minimum_page_contrast
            )

            sample = self._analysis_sample(grayscale)
            try:
                binary = sample.point(
                    lambda pixel: 0 if pixel <= threshold else 255,
                    mode="L",
                )
                try:
                    row_projection, column_projection = self._projections(binary)
                    line_bands = self._active_bands(
                        row_projection,
                        max(1, round(binary.width * 0.002)),
                        max(1, round(binary.height * 0.006)),
                    )
                    column_bands = self._active_bands(
                        column_projection,
                        max(1, round(binary.height * 0.003)),
                        max(2, round(binary.width * 0.025)),
                    )
                    region_bands = [
                        (start, end)
                        for start, end in column_bands
                        if end - start + 1 >= max(2, round(binary.width * 0.08))
                    ]
                    isolated_pixel_ratio = self._isolated_pixel_ratio(binary)
                finally:
                    binary.close()
            finally:
                sample.close()

            has_structured_foreground = (
                bool(line_bands)
                and bool(region_bands)
                and isolated_pixel_ratio
                <= self.config.quality_evaluation.maximum_isolated_pixel_ratio
            )
            is_blank = luminance_stddev == 0 or (
                low_signal and not has_structured_foreground
            )
            layout, layout_confidence, recommended_psm = self._classify_layout(
                is_blank=is_blank,
                foreground_density=foreground_density,
                line_count=len(line_bands),
                region_count=len(region_bands),
                column_projection=column_projection,
            )
            warnings: list[str] = []
            if is_blank:
                warnings.append("Page appears blank or has no measurable contrast.")
            if contrast < self.config.quality_evaluation.minimum_page_contrast:
                warnings.append("Page contrast is low.")
            if (
                isolated_pixel_ratio
                > self.config.quality_evaluation.maximum_isolated_pixel_ratio
            ):
                warnings.append("Page contains a high proportion of isolated foreground pixels.")
            if width < 100 or height < 100:
                warnings.append("Image dimensions are small for page OCR.")
            if (
                layout_confidence
                < self.config.quality_evaluation.minimum_layout_confidence
            ):
                recommended_psm = TesseractPSM.AUTO
                warnings.append("Layout confidence is low; using automatic page segmentation.")

            return PageAnalysisResult(
                image_width=width,
                image_height=height,
                image_dpi=self._read_dpi(image.info),
                mean_luminance=mean_luminance,
                luminance_stddev=luminance_stddev,
                percentile_05_luminance=p05,
                percentile_95_luminance=p95,
                contrast=contrast,
                foreground_density=foreground_density,
                isolated_pixel_ratio=isolated_pixel_ratio,
                estimated_line_count=len(line_bands),
                estimated_region_count=len(region_bands),
                layout=layout,
                layout_confidence=layout_confidence,
                recommended_psm=recommended_psm,
                is_blank=is_blank,
                warnings=tuple(warnings),
            )
        finally:
            grayscale.close()

    @staticmethod
    def _histogram_percentile(
        histogram: list[int],
        total: int,
        percentile: float,
    ) -> float:
        target = max(1, math.ceil(total * percentile))
        cumulative = 0
        for value, count in enumerate(histogram):
            cumulative += count
            if cumulative >= target:
                return float(value)
        return 255.0

    @staticmethod
    def _read_dpi(image_info: Mapping[str, Any]) -> tuple[float, float] | None:
        raw_dpi = image_info.get("dpi")
        try:
            if isinstance(raw_dpi, (int, float)):
                x_dpi = y_dpi = float(raw_dpi)
            elif isinstance(raw_dpi, (tuple, list)) and len(raw_dpi) == 2:
                x_dpi, y_dpi = float(raw_dpi[0]), float(raw_dpi[1])
            else:
                return None
        except (TypeError, ValueError):
            return None
        if (
            not math.isfinite(x_dpi)
            or not math.isfinite(y_dpi)
            or x_dpi <= 0
            or y_dpi <= 0
        ):
            return None
        return x_dpi, y_dpi

    @staticmethod
    def _analysis_sample(image: Image.Image, max_dimension: int = 512) -> Image.Image:
        scale = min(1.0, max_dimension / max(image.size))
        if scale == 1:
            return image.copy()
        size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        return image.resize(size, Image.Resampling.BILINEAR)

    @staticmethod
    def _projections(image: Image.Image) -> tuple[list[int], list[int]]:
        pixels = image.load()
        rows = [
            sum(pixels[x, y] == 0 for x in range(image.width))
            for y in range(image.height)
        ]
        columns = [
            sum(pixels[x, y] == 0 for y in range(image.height))
            for x in range(image.width)
        ]
        return rows, columns

    @staticmethod
    def _active_bands(
        projection: list[int],
        minimum_activity: int,
        merge_gap: int,
    ) -> list[tuple[int, int]]:
        bands: list[tuple[int, int]] = []
        start: int | None = None
        last_active: int | None = None
        for index, value in enumerate(projection):
            if value >= minimum_activity:
                if start is None:
                    start = index
                last_active = index
            elif (
                start is not None
                and last_active is not None
                and index - last_active > merge_gap
            ):
                bands.append((start, last_active))
                start = None
                last_active = None
        if start is not None and last_active is not None:
            bands.append((start, last_active))
        return bands

    @staticmethod
    def _isolated_pixel_ratio(image: Image.Image) -> float:
        pixels = image.load()
        foreground_count = 0
        isolated_count = 0
        for y in range(image.height):
            for x in range(image.width):
                if pixels[x, y] != 0:
                    continue
                foreground_count += 1
                neighbors = sum(
                    pixels[neighbor_x, neighbor_y] == 0
                    for neighbor_y in range(max(0, y - 1), min(image.height, y + 2))
                    for neighbor_x in range(max(0, x - 1), min(image.width, x + 2))
                    if (neighbor_x, neighbor_y) != (x, y)
                )
                if neighbors == 0:
                    isolated_count += 1
        return isolated_count / foreground_count if foreground_count else 0.0

    def _classify_layout(
        self,
        *,
        is_blank: bool,
        foreground_density: float,
        line_count: int,
        region_count: int,
        column_projection: list[int],
    ) -> tuple[PageLayout, float, TesseractPSM]:
        if is_blank:
            return PageLayout.BLANK, 1.0, TesseractPSM.AUTO
        if line_count <= 2 or foreground_density < 0.003:
            confidence = 0.78 if line_count > 0 else 0.4
            return PageLayout.SPARSE, confidence, TesseractPSM.SPARSE_TEXT
        if region_count >= 2 and line_count >= 3:
            return PageLayout.MULTI_REGION, 0.72, TesseractPSM.AUTO

        active_columns = [
            index for index, count in enumerate(column_projection) if count > 0
        ]
        content_width_ratio = (
            (active_columns[-1] - active_columns[0] + 1) / len(column_projection)
            if active_columns and column_projection
            else 0.0
        )
        if content_width_ratio < 0.7:
            return PageLayout.SINGLE_BLOCK, 0.72, TesseractPSM.SINGLE_BLOCK
        return PageLayout.SINGLE_COLUMN, 0.72, TesseractPSM.SINGLE_COLUMN
