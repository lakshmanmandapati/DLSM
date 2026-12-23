"""Local PDF layout detection and visual region classification."""
import io
from dataclasses import dataclass, replace
from functools import lru_cache
from math import ceil, floor

from PIL import Image, ImageOps

from app.core.config import settings


class LayoutModelUnavailable(RuntimeError):
    """The local detector could not be loaded."""


@dataclass(frozen=True)
class Region:
    kind: str
    confidence: float
    # Coordinates are normalized to the rendered page (top-left origin).
    bbox: tuple[float, float, float, float]
    classification_confidence: float | None = None

    def metadata(self) -> dict:
        return {"type": self.kind, "bbox": list(self.bbox),
                "confidence": self.confidence,
                "classification_confidence": self.classification_confidence}

    def crop(self, image: Image.Image, padding: float = 0) -> Image.Image:
        x0, y0, x1, y1 = self.bbox
        dx, dy = (x1 - x0) * padding, (y1 - y0) * padding
        return image.crop((max(0, floor((x0 - dx) * image.width)),
                           max(0, floor((y0 - dy) * image.height)),
                           min(image.width, ceil((x1 + dx) * image.width)),
                           min(image.height, ceil((y1 + dy) * image.height))))

    def image_bytes(self, image: Image.Image, padding: float = 0) -> bytes:
        with self.crop(image, padding) as crop:
            output = io.BytesIO()
            crop.save(output, format="PNG")
            return output.getvalue()


@lru_cache(maxsize=1)
def _layout_model(model_name: str, device: str):
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    processor = AutoImageProcessor.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForObjectDetection.from_pretrained(
        model_name, trust_remote_code=False, use_safetensors=True).to(device).eval()
    return processor, model


@lru_cache(maxsize=1)
def _figure_classifier(model_name: str, device: str):
    from transformers import AutoModelForZeroShotImageClassification, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForZeroShotImageClassification.from_pretrained(
        model_name, trust_remote_code=False, use_safetensors=True).to(device).eval()
    return processor, model


_FIGURE_TYPES = {
    "chart": "a statistical chart or graph with data axes, bars, or pie sectors",
    "diagram": "a technical diagram, schematic, flowchart or labeled engineering illustration",
    "text": "a scanned text document, printed paragraph, receipt or invoice",
    "table": "a grid of tabular data or invoice line items",
    "formula": "a standalone mathematical equation or formula",
    "photo": "a photograph or artistic picture",
    "decoration": "a logo, signature, stamp, barcode, icon or decorative graphic",
    "screenshot": "a screenshot of a software interface",
    "other": "an unidentified image or blank background",
}


def classify_figure(image: Image.Image) -> tuple[str, float]:
    import torch

    processor, model = _figure_classifier(settings.VISION_CLASSIFIER_MODEL, settings.LAYOUT_DEVICE)
    # Preserve the entire crop for CLIP's square input, including axes and labels.
    side = max(image.size)
    with ImageOps.pad(image, (side, side), color="white") as square:
        inputs = processor(images=square, text=list(_FIGURE_TYPES.values()),
                           padding=True, return_tensors="pt").to(settings.LAYOUT_DEVICE)
        with torch.inference_mode():
            scores = model(**inputs).logits_per_image[0].softmax(dim=-1)
    score, index = scores.max(dim=0)
    return list(_FIGURE_TYPES)[index.item()], float(score.item())


def detect_regions(image: Image.Image) -> list[Region]:
    """Detect page elements using a local RT-DETR layout model."""
    import torch

    try:
        processor, model = _layout_model(settings.LAYOUT_MODEL, settings.LAYOUT_DEVICE)
    except Exception as exc:
        raise LayoutModelUnavailable("Could not load the local layout model") from exc
    inputs = processor(images=image, return_tensors="pt").to(settings.LAYOUT_DEVICE)
    with torch.inference_mode():
        outputs = model(**inputs)
    prediction = processor.post_process_object_detection(
        outputs, threshold=settings.LAYOUT_CONFIDENCE_THRESHOLD,
        target_sizes=[(image.height, image.width)])[0]
    regions = []
    for score, label, box in zip(prediction["scores"], prediction["labels"], prediction["boxes"]):
        x0, y0, x1, y1 = box.tolist()
        bbox = tuple(max(0.0, min(1.0, value)) for value in
                     (x0 / image.width, y0 / image.height, x1 / image.width, y1 / image.height))
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        kind = model.config.id2label[label.item()].lower().replace(" ", "_")
        regions.append(Region(kind, float(score.item()), bbox))
    return regions


def _overlap(a: Region, b: Region) -> float:
    x0, y0, x1, y1 = a.bbox
    u0, v0, u1, v1 = b.bbox
    intersection = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return intersection / min((x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0))


def select_regions(image: Image.Image, regions: list[Region],
                   rejected: list[dict] | None = None) -> tuple[list[Region], list[Region], list[Region]]:
    """Select high-confidence charts/diagrams and separately detected formula regions."""
    visuals, formulas, text_regions = [], [], []
    for region in sorted(regions, key=lambda r: r.confidence, reverse=True):
        if region.confidence < settings.VISION_REGION_CONFIDENCE:
            if rejected is not None and region.kind in {"chart", "diagram", "image", "figure"}:
                rejected.append({**region.metadata(), "reason": "Below region confidence threshold"})
            continue
        if region.kind in {"formula", "display_formula", "inline_formula"}:
            if not any(_overlap(region, prior) > 0.8 for prior in formulas):
                formulas.append(region)
            continue
        if region.kind in {"text", "table", "doc_title", "paragraph_title", "abstract", "content",
                           "header", "footer", "footnote", "reference", "reference_content", "figure_title"}:
            text_regions.append(region)
            continue
        if region.kind not in {"chart", "diagram", "image", "figure"}:
            continue
        if any(_overlap(region, prior) > 0.8 for prior in visuals):
            continue
        # A region labeled as an image can contain text, a stamp, or a photo.
        if region.kind in {"image", "figure"}:
            try:
                with region.crop(image) as crop:
                    kind, score = classify_figure(crop)
            except Exception as exc:
                if rejected is not None:
                    rejected.append({**region.metadata(), "reason": f"Image classification failed ({type(exc).__name__})",
                                     "classification_failed": True})
                continue
            if kind in {"text", "table"} and score >= settings.VISION_CLASSIFIER_CONFIDENCE:
                text_regions.append(replace(region, kind=kind, classification_confidence=score))
            if kind not in {"chart", "diagram"} or score < settings.VISION_CLASSIFIER_CONFIDENCE:
                if rejected is not None:
                    rejected.append({**region.metadata(), "classification": kind,
                                     "classification_confidence": score,
                                     "reason": "Below classifier confidence threshold" if score < settings.VISION_CLASSIFIER_CONFIDENCE
                                     else "Region type outside vision scope"})
                continue
            region = replace(region, kind=kind, classification_confidence=score)
        visuals.append(region)
    return sorted(visuals, key=lambda r: (r.bbox[1], r.bbox[0])), formulas, text_regions
