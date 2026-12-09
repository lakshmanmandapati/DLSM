"""Pillow-based image preparation for OCR."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from PIL import Image, ImageFilter, ImageOps

from .config import DenoisingMethod, InversionMode, OCRConfig, ThresholdingMethod

MAX_DESKEW_WIDTH = 480


@dataclass(frozen=True, slots=True)
class ImagePreprocessor:
    """Image operations used by both the OCR engine and benchmark."""

    config: OCRConfig = field(default_factory=OCRConfig)

    @staticmethod
    def validate_image(image: Image.Image) -> None:
        """Reject non-Pillow, closed, and zero-sized images."""
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a Pillow Image.Image instance.")
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError("image dimensions must both be greater than zero.")
        try:
            image.load()
        except (OSError, ValueError) as error:
            raise ValueError("image must be open and contain readable pixel data.") from error

    def to_grayscale(self, image: Image.Image) -> Image.Image:
        """Return an independent 8-bit grayscale image with the same dimensions."""
        self.validate_image(image)
        if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            try:
                composite = Image.alpha_composite(background, rgba)
                try:
                    return ImageOps.grayscale(composite)
                finally:
                    composite.close()
            finally:
                rgba.close()
                background.close()
        return ImageOps.grayscale(image)

    def otsu_threshold(self, image: Image.Image) -> int:
        """Calculate the global Otsu threshold for an image."""
        grayscale = self.to_grayscale(image)
        try:
            histogram = grayscale.histogram()
        finally:
            grayscale.close()
        return self._otsu_threshold_from_histogram(histogram)

    @staticmethod
    def _otsu_threshold_from_histogram(histogram: list[int]) -> int:
        total = sum(histogram)
        if total == 0:
            raise ValueError("image contains no pixels to threshold.")
        weighted_total = sum(value * count for value, count in enumerate(histogram))
        background_weight = 0
        background_sum = 0
        best_variance = -1.0
        best_threshold = 127

        for threshold, count in enumerate(histogram):
            background_weight += count
            if background_weight == 0:
                continue
            foreground_weight = total - background_weight
            if foreground_weight == 0:
                break
            background_sum += threshold * count
            background_mean = background_sum / background_weight
            foreground_mean = (weighted_total - background_sum) / foreground_weight
            variance = (
                background_weight
                * foreground_weight
                * (background_mean - foreground_mean) ** 2
            )
            if variance > best_variance:
                best_variance = variance
                best_threshold = threshold
        return best_threshold

    def apply_otsu_threshold(self, image: Image.Image) -> Image.Image:
        """Return an L-mode black-and-white image using Otsu thresholding."""
        grayscale = self.to_grayscale(image)
        try:
            threshold = self.otsu_threshold(grayscale)
            return grayscale.point(
                lambda pixel: 0 if pixel <= threshold else 255,
                mode="L",
            )
        finally:
            grayscale.close()

    def apply_sauvola_threshold(
        self,
        image: Image.Image,
        *,
        block_size: int | None = None,
        k: float | None = None,
        r: float | None = None,
    ) -> Image.Image:
        """Apply local Sauvola thresholding, including on images smaller than a window."""
        window_size = (
            self.config.thresholding.block_size if block_size is None else block_size
        )
        sauvola_k = self.config.thresholding.sauvola_k if k is None else k
        sauvola_r = self.config.thresholding.sauvola_r if r is None else r
        self._validate_sauvola_options(window_size, sauvola_k, sauvola_r)

        grayscale = self.to_grayscale(image)
        try:
            width, height = grayscale.size
            radius = window_size // 2
            pixels = grayscale.load()
            column_sums = [0] * width
            column_square_sums = [0] * width
            for y in range(min(height, radius + 1)):
                for x in range(width):
                    pixel = pixels[x, y]
                    column_sums[x] += pixel
                    column_square_sums[x] += pixel * pixel

            output = bytearray(width * height)
            for y in range(height):
                if y:
                    leaving_y = y - radius - 1
                    entering_y = y + radius
                    if leaving_y >= 0:
                        for x in range(width):
                            pixel = pixels[x, leaving_y]
                            column_sums[x] -= pixel
                            column_square_sums[x] -= pixel * pixel
                    if entering_y < height:
                        for x in range(width):
                            pixel = pixels[x, entering_y]
                            column_sums[x] += pixel
                            column_square_sums[x] += pixel * pixel

                top = max(0, y - radius)
                bottom = min(height, y + radius + 1)
                vertical_count = bottom - top
                first_right = min(width, radius + 1)
                running_sum = sum(column_sums[:first_right])
                running_square_sum = sum(column_square_sums[:first_right])

                for x in range(width):
                    if x:
                        leaving_x = x - radius - 1
                        entering_x = x + radius
                        if leaving_x >= 0:
                            running_sum -= column_sums[leaving_x]
                            running_square_sum -= column_square_sums[leaving_x]
                        if entering_x < width:
                            running_sum += column_sums[entering_x]
                            running_square_sum += column_square_sums[entering_x]

                    left = max(0, x - radius)
                    right = min(width, x + radius + 1)
                    sample_count = vertical_count * (right - left)
                    mean = running_sum / sample_count
                    variance = max(
                        0.0,
                        running_square_sum / sample_count - mean * mean,
                    )
                    standard_deviation = math.sqrt(variance)
                    threshold = mean * (
                        1 + sauvola_k * (standard_deviation / sauvola_r - 1)
                    )
                    output[y * width + x] = (
                        0 if pixels[x, y] <= threshold else 255
                    )
            return Image.frombytes("L", (width, height), bytes(output))
        finally:
            grayscale.close()

    @staticmethod
    def _validate_sauvola_options(
        block_size: int,
        k: float,
        r: float,
    ) -> None:
        if (
            isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 3
            or block_size % 2 == 0
        ):
            raise ValueError("Sauvola block_size must be an odd integer of 3 or more.")
        if (
            isinstance(k, bool)
            or not isinstance(k, (int, float))
            or not math.isfinite(k)
            or not 0 <= k <= 1
        ):
            raise ValueError("Sauvola k must be a finite number from 0 to 1.")
        if (
            isinstance(r, bool)
            or not isinstance(r, (int, float))
            or not math.isfinite(r)
            or not 0 < r <= 255
        ):
            raise ValueError("Sauvola r must be greater than 0 and at most 255.")

    def denoise(self, image: Image.Image) -> Image.Image:
        """Return a grayscale copy filtered with the configured denoising method."""
        grayscale = self.to_grayscale(image)
        try:
            if self.config.denoising.method is DenoisingMethod.MEDIAN:
                return grayscale.filter(
                    ImageFilter.MedianFilter(
                        size=self.config.denoising.kernel_size
                    )
                )
            radius = max(0.0, (self.config.denoising.kernel_size - 1) / 2)
            return grayscale.filter(ImageFilter.GaussianBlur(radius=radius))
        finally:
            grayscale.close()

    def needs_inversion(self, image: Image.Image) -> bool:
        """Detect dark page backgrounds from the median border luminance."""
        grayscale = self.to_grayscale(image)
        try:
            width, height = grayscale.size
            pixels = grayscale.load()
            border_width = max(1, min(width, height) // 20)
            sample_step = max(1, max(width, height) // 512)
            border_pixels = [
                pixels[x, y]
                for y in range(0, height, sample_step)
                for x in range(0, width, sample_step)
                if (
                    x < border_width
                    or x >= width - border_width
                    or y < border_width
                    or y >= height - border_width
                )
            ]
            border_pixels.sort()
            median = border_pixels[len(border_pixels) // 2]
            return median < self.config.inversion.threshold
        finally:
            grayscale.close()

    def invert(self, image: Image.Image) -> Image.Image:
        """Return an inverted grayscale copy of an image."""
        grayscale = self.to_grayscale(image)
        try:
            return ImageOps.invert(grayscale)
        finally:
            grayscale.close()

    def apply_inversion(self, image: Image.Image) -> Image.Image:
        """Apply the configured inversion policy without mutating the input."""
        self.validate_image(image)
        mode = self.config.inversion.mode
        if mode is InversionMode.ALWAYS or (
            mode is InversionMode.AUTO and self.needs_inversion(image)
        ):
            return self.invert(image)
        return self.to_grayscale(image)

    def estimate_skew_angle(
        self,
        image: Image.Image,
        *,
        max_width: int = MAX_DESKEW_WIDTH,
    ) -> float:
        """Estimate skew using the benchmark's bounded projection-score search."""
        if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
            raise ValueError("max_width must be a positive integer.")
        grayscale = self.to_grayscale(image)
        if grayscale.width > max_width:
            resized_height = max(
                1,
                round(grayscale.height * max_width / grayscale.width),
            )
            resized = grayscale.resize(
                (max_width, resized_height),
                Image.Resampling.BILINEAR,
            )
            grayscale.close()
            grayscale = resized

        try:
            thresholded = self.apply_otsu_threshold(grayscale)
            try:
                pixels = thresholded.load()

                def projection_score() -> int:
                    row_counts = [
                        sum(pixels[x, y] == 0 for x in range(thresholded.width))
                        for y in range(thresholded.height)
                    ]
                    return sum(count * count for count in row_counts)

                baseline_score = projection_score()
                best_angle = 0.0
                best_score = baseline_score
                deskew_config = self.config.deskew
                search_steps = math.ceil(
                    deskew_config.max_angle_degrees
                    / deskew_config.angle_step_degrees
                )
                for step in range(-search_steps, search_steps + 1):
                    angle = step * deskew_config.angle_step_degrees
                    if (
                        angle == 0
                        or abs(angle) > deskew_config.max_angle_degrees
                    ):
                        continue
                    rotated = thresholded.rotate(
                        angle,
                        resample=Image.Resampling.NEAREST,
                        expand=False,
                        fillcolor=255,
                    )
                    try:
                        rotated_pixels = rotated.load()
                        row_counts = [
                            sum(
                                rotated_pixels[x, y] == 0
                                for x in range(rotated.width)
                            )
                            for y in range(rotated.height)
                        ]
                        score = sum(count * count for count in row_counts)
                    finally:
                        rotated.close()
                    if score > best_score:
                        best_score = score
                        best_angle = angle

                if best_score < baseline_score * 1.001:
                    return 0.0
                if abs(best_angle) < deskew_config.angle_step_degrees / 2:
                    return 0.0
                return best_angle
            finally:
                thresholded.close()
        finally:
            grayscale.close()

    def deskew(self, image: Image.Image) -> Image.Image:
        """Rotate by the estimated angle while keeping the original dimensions."""
        grayscale = self.to_grayscale(image)
        try:
            angle = self.estimate_skew_angle(grayscale)
            return self._rotate_by_angle(grayscale, angle)
        finally:
            grayscale.close()

    @staticmethod
    def _rotate_by_angle(
        image: Image.Image,
        angle: float,
        *,
        binary: bool | None = None,
    ) -> Image.Image:
        if angle == 0:
            return image.copy()
        grayscale = ImageOps.grayscale(image)
        try:
            is_binary = (
                sum(count > 0 for count in grayscale.histogram()) <= 2
                if binary is None
                else binary
            )
            return grayscale.rotate(
                angle,
                resample=(
                    Image.Resampling.NEAREST
                    if is_binary
                    else Image.Resampling.BICUBIC
                ),
                expand=False,
                fillcolor=255,
            )
        finally:
            grayscale.close()

    def preprocess_method(
        self,
        image: Image.Image,
        method: str,
    ) -> tuple[Image.Image, float | None]:
        """Run one named preprocessing operation for benchmark compatibility."""
        self.validate_image(image)
        if method == "original":
            return image.copy(), None
        if method == "grayscale":
            return self.to_grayscale(image), None
        if method == "deskew":
            grayscale = self.to_grayscale(image)
            try:
                angle = self.estimate_skew_angle(grayscale)
                return self._rotate_by_angle(grayscale, angle, binary=False), angle
            finally:
                grayscale.close()
        if method not in {
            "threshold",
            "denoise_threshold",
            "threshold_deskew",
        }:
            raise ValueError(f"Unknown preprocessing method: {method}")

        grayscale = self.to_grayscale(image)
        denoised: Image.Image | None = None
        thresholded: Image.Image | None = None
        try:
            if method == "denoise_threshold":
                denoised = grayscale.filter(ImageFilter.MedianFilter(size=3))
            thresholded = self.apply_otsu_threshold(
                denoised if denoised is not None else grayscale
            )
            if method != "threshold_deskew":
                result = thresholded
                thresholded = None
                return result, None
            angle = self.estimate_skew_angle(thresholded)
            result = self._rotate_by_angle(thresholded, angle, binary=True)
            return result, angle
        finally:
            grayscale.close()
            if denoised is not None:
                denoised.close()
            if thresholded is not None:
                thresholded.close()

    def preprocess(self, image: Image.Image) -> Image.Image:
        """Apply configured operations in order and return an independent L image."""
        self.validate_image(image)
        processed = self.to_grayscale(image)
        try:
            if self.config.inversion.mode is not InversionMode.NEVER:
                inverted = self.apply_inversion(processed)
                processed.close()
                processed = inverted
            if self.config.denoising.enabled:
                denoised = self.denoise(processed)
                processed.close()
                processed = denoised
            if self.config.thresholding.enabled:
                if self.config.thresholding.method is ThresholdingMethod.OTSU:
                    thresholded = self.apply_otsu_threshold(processed)
                else:
                    thresholded = self.apply_sauvola_threshold(processed)
                processed.close()
                processed = thresholded
            if self.config.deskew.enabled:
                deskewed = self.deskew(processed)
                processed.close()
                processed = deskewed
            return processed
        except Exception:
            processed.close()
            raise
