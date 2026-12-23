"""It describes a PICTURE in a sentence or two, so the picture becomes searchable."""
import base64
import io
import logging
import random
import time
from dataclasses import dataclass
from typing import Optional

from app.core.config import settings
from app.services.pacing import RatePacer

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
    "gemini": "gemini-3.5-flash-lite",
}

PROMPT = (
    "Describe this image for a document search index in at most three sentences. "
    "Say what kind of image it is (chart, diagram, table, photo, scanned page...) "
    "and the key facts it shows: labels, numbers, relationships. "
    "Do not speculate beyond what is visible."
)

vision_pacer = RatePacer()

_transport = None


def enabled() -> bool:
    """Is captioning switched on at all?"""
    return settings.VISION_PROVIDER != "off"


def _model() -> str:
    return settings.VISION_MODEL or DEFAULT_MODELS.get(settings.VISION_PROVIDER, "")


def _api_key() -> str:
    if settings.VISION_API_KEY:
        return settings.VISION_API_KEY
    if settings.VISION_PROVIDER == "groq":
        return settings.GROQ_API_KEY
    if settings.VISION_PROVIDER == "gemini":
        return settings.GEMINI_API_KEY
    return ""


def _shrink_to_jpeg(image_bytes: bytes) -> bytes:
    """Downscale to _MAX_SIDE and re-encode as JPEG, freeing the original."""
    from app.services.ocr import _open_image

    with _open_image(image_bytes) as image:
        image.thumbnail((settings.VISION_MAX_IMAGE_SIDE, settings.VISION_MAX_IMAGE_SIDE))
        rgb = image.convert("RGB")
    out = io.BytesIO()
    rgb.save(out, format="JPEG", quality=80)
    rgb.close()
    return out.getvalue()


@dataclass(frozen=True)
class CaptionResult:
    caption: Optional[str] = None
    error: Optional[str] = None
    attempts: int = 0
    usage: dict | None = None


def new_summary() -> dict:
    return {"provider": settings.VISION_PROVIDER, "model": _model() if enabled() else None,
            "status": "disabled" if not enabled() else "not_applicable",
            "attempted": 0, "requests": 0, "succeeded": 0, "failed": 0, "skipped": 0, "pages": []}


def record_result(summary: dict, page: int, result: Optional[CaptionResult], reason: str = "",
                  *, region: dict | None = None) -> None:
    if result is None:
        summary["skipped"] += 1
        summary["pages"].append({"page": page, "status": "skipped", "reason": reason, **(region or {})})
    else:
        summary["attempted"] += 1
        summary["requests"] = summary.get("requests", 0) + result.attempts
        status = "succeeded" if result.caption else "failed"
        summary[status] += 1
        detail = {"page": page, "status": status, "attempts": result.attempts, **(region or {})}
        if result.error:
            detail["reason"] = result.error
        if region and result.caption:
            detail["caption"] = result.caption
        if result.usage:
            detail["usage"] = result.usage
            aggregate = summary.setdefault("usage", {})
            for key, amount in result.usage.items():
                aggregate[key] = aggregate.get(key, 0) + amount
        summary["pages"].append(detail)
    if summary["failed"] or summary["skipped"]:
        summary["status"] = "partial" if summary["succeeded"] else ("failed" if summary["failed"] else "skipped")
    elif summary["succeeded"]:
        summary["status"] = "completed"


def caption_image(image_bytes: bytes) -> Optional[str]:
    """A short description of the image, or None (legacy callers)."""
    return describe_image(image_bytes).caption


def describe_image(image_bytes: bytes, *, region_type: str | None = None) -> CaptionResult:
    """Make a paced request with bounded retries for transient provider failures."""
    import httpx
    from app.services.embedding import gemini_retry_hint

    if not enabled():
        return CaptionResult(error="Vision is disabled")
    key = _api_key()
    if not key:
        logger.warning("VISION_PROVIDER=%s but no API key is set; skipping captions.", settings.VISION_PROVIDER)
        return CaptionResult(error="Vision API key is missing")
    try:
        encoded = base64.b64encode(_shrink_to_jpeg(image_bytes)).decode("ascii")
    except Exception as exc:
        logger.warning("Vision image preparation failed: %s", type(exc).__name__)
        return CaptionResult(error=f"Image preparation failed ({type(exc).__name__})")

    prompt = PROMPT if region_type is None else (
        f"Describe the {region_type} in this crop for a document search index. "
        "List visible labels and their numerical values in order, including units when shown. "
        "Describe relationships only when supported by the visual evidence and consistent with the listed values. "
        "Use at most three sentences and do not infer unreadable data."
    )
    if settings.VISION_PROVIDER == "groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {key}"}
        body = {"model": _model(), "max_tokens": settings.VISION_MAX_OUTPUT_TOKENS if region_type else 200,
                "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
        ]}]}
    else:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{_model()}:generateContent"
        headers = {"x-goog-api-key": key}
        generation = {"maxOutputTokens": settings.VISION_MAX_OUTPUT_TOKENS if region_type else 1024}
        if _model() == "gemini-3.8-flash":
            generation["thinkingConfig"] = {"thinkingLevel": "LOW"}
        body = {"contents": [{"parts": [{"text": prompt},
                {"inlineData": {"mimeType": "image/jpeg", "data": encoded}}]}],
                "generationConfig": generation}

    reason = "Vision request failed"
    attempts = 0
    usage = None
    with httpx.Client(timeout=settings.VISION_TIMEOUT_SECONDS, transport=_transport) as client:
        for attempt in range(settings.VISION_MAX_RETRIES + 1):
            hint = None
            try:
                vision_pacer.acquire(1, 0, settings.VISION_REQUESTS_PER_MINUTE, 0, max_wait=60)
                attempts += 1
                response = client.post(url, headers=headers, json=body)
                status = response.status_code
                if status >= 400:
                    reason = f"HTTP {status}"
                    if status not in (408, 429) and status < 500:
                        break
                    hint = gemini_retry_hint(response)
                else:
                    data = response.json()
                    if settings.VISION_PROVIDER == "groq":
                        raw = data.get("usage", {})
                        usage = _token_usage(raw, "prompt_tokens", "completion_tokens", "total_tokens")
                        text = data["choices"][0]["message"]["content"]
                    else:
                        raw = data.get("usageMetadata", {})
                        usage = _token_usage(raw, "promptTokenCount", "candidatesTokenCount", "totalTokenCount",
                                             "thoughtsTokenCount")
                        candidate = data["candidates"][0]
                        parts = candidate.get("content", {}).get("parts", [])
                        text = " ".join(part.get("text", "") for part in parts if not part.get("thought"))
                    text = " ".join((text or "").split())
                    if text:
                        return CaptionResult(caption=text, attempts=attempts, usage=usage)
                    reason = "Provider returned no caption"
                    break
            except httpx.TransportError as exc:
                reason = type(exc).__name__
            except (TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
                reason = f"Vision response or pacing failed ({type(exc).__name__})"
                break
            if attempt >= settings.VISION_MAX_RETRIES or (hint is not None and hint > 60):
                break
            delay = max(hint or 0, min(60, 2 ** (attempt + 1) + random.uniform(0, 1)))
            logger.warning("Vision %s; retrying in %.1fs", reason, delay)
            time.sleep(delay)
    logger.warning("Vision caption failed after %s request(s): %s", attempts, reason)
    return CaptionResult(error=reason, attempts=attempts, usage=usage)


def _token_usage(raw: dict, input_key: str, output_key: str, total_key: str,
                 thinking_key: str = "") -> dict:
    if not isinstance(raw, dict):
        return {}
    keys = {"input_tokens": input_key, "output_tokens": output_key,
            "total_tokens": total_key, "thinking_tokens": thinking_key}
    return {key: raw[field] for key, field in keys.items()
            if isinstance(raw.get(field), int) and not isinstance(raw[field], bool)}


def caption_block(caption: Optional[str]) -> str:
    """The text a caption is indexed as (empty when there is none)."""
    return f"\n[Image description] {caption}\n" if caption else ""
