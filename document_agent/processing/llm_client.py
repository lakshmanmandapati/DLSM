"""Shared, synchronous Groq transport for structured document tasks."""

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any, TypeVar

from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, APITimeoutError, Groq, GroqError, RateLimitError
from pydantic import BaseModel, ValidationError

from document_agent.processing.provider_quota import ProviderQuota, estimate_input_tokens, retry_delay
from document_agent.processing.research_activity import check_research_cancelled
from document_agent.processing.shared_provider_quota import QuotaCoordinationError, SharedProviderQuota


load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_REQUEST_TIMEOUT_SECONDS = 20.0
_LOGGABLE_PROVIDER_CODES = frozenset({
    "context_length_exceeded",
    "invalid_api_key",
    "json_validate_failed",
    "rate_limit_exceeded",
    "upstream_error",
})
logger = logging.getLogger(__name__)
# SDK DEBUG records include serialized request options and provider headers.
logging.getLogger("groq._base_client").addFilter(lambda record: record.levelno >= logging.INFO)
_PROVIDER_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="document-provider")
_PROVIDER_SLOTS = threading.BoundedSemaphore(4)
_QUOTA: ProviderQuota | SharedProviderQuota = SharedProviderQuota()


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)
Result = TypeVar("Result")


@dataclass
class ProviderRequests:
    count: int = 0
    deferred: int = 0
    estimated_prompt_tokens: int = 0
    actual_total_tokens: int = 0
    usage_reports: int = 0
    retry_at: float = 0.0

    @property
    def retry_after(self) -> float:
        return max(0.0, self.retry_at - time.monotonic())


_request_tally: ContextVar[ProviderRequests | None] = ContextVar("groq_request_tally", default=None)


@contextmanager
def count_provider_requests() -> Iterator[ProviderRequests]:
    """Count dispatched SDK calls in the current worker task."""
    tally = ProviderRequests()
    token = _request_tally.set(tally)
    try:
        yield tally
    finally:
        _request_tally.reset(token)


class LLMError(RuntimeError):
    """A structured request could not be completed."""

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMConfigurationError(LLMError):
    """Required provider configuration is missing."""


class LLMTimeoutError(LLMError):
    """The provider request timed out."""


class LLMDeadlineError(LLMTimeoutError):
    """The caller's wall-clock deadline prevented or interrupted a request."""


class LLMRateLimitError(LLMError):
    """The provider rate-limited the request."""


class LLMAdmissionDeferred(LLMRateLimitError):
    """Capacity or coordination is temporarily unavailable before dispatch."""


class LLMProviderError(LLMError):
    """The provider could not serve the request."""


class LLMConnectionError(LLMProviderError):
    """The provider could not be reached."""


class LLMProviderRejectedError(LLMProviderError):
    """The provider rejected the request with a non-retryable status."""


class LLMAuthenticationError(LLMProviderRejectedError):
    """The provider rejected credentials or model permissions."""


class LLMResponseError(LLMError):
    """The completion was missing, incomplete, or invalid."""


class LLMProviderJSONError(LLMResponseError):
    """The provider rejected its generated JSON."""


class LLMJSONParseError(LLMResponseError):
    """The response could not be parsed as unambiguous JSON."""


class LLMSemanticError(LLMResponseError):
    """Parsed JSON failed local response contract validation."""


class LLMInputLimitError(LLMError):
    """The serialized request exceeded its task's input budget."""


class LLMOutputLimitError(LLMError):
    """The provider completion exceeded its task's output budget."""


class LLMTruncatedResponseError(LLMOutputLimitError):
    """The completion ended at its token allowance."""


class LLMQuotaExceededError(LLMInputLimitError):
    """The request cannot fit even in an empty configured quota window."""


class LLMCancelledError(LLMError):
    """A background operation relinquished its provider call."""


@dataclass
class _DispatchControl:
    deadline: float
    lock: threading.Lock = field(default_factory=threading.Lock)
    stopped: bool = False

    def check(self) -> None:
        check_provider_cancelled()
        if self.stopped or time.monotonic() >= self.deadline:
            raise LLMDeadlineError("The caller's deadline is exhausted.")


_dispatch_control: ContextVar[_DispatchControl | None] = ContextVar("provider_dispatch_control", default=None)
_cancel_events: ContextVar[tuple[threading.Event, ...]] = ContextVar("provider_cancel_events", default=())


@contextmanager
def cancel_provider_on(*events: threading.Event) -> Iterator[None]:
    """Stop waiting and prevent later dispatch when a background claim is lost."""
    token = _cancel_events.set((*_cancel_events.get(), *events))
    try:
        yield
    finally:
        _cancel_events.reset(token)


def check_provider_cancelled() -> None:
    check_research_cancelled()
    if any(event.is_set() for event in _cancel_events.get()):
        raise LLMCancelledError("The provider operation was cancelled.")


def is_transient_provider_error(error: LLMError) -> bool:
    return (
        isinstance(error, (LLMTimeoutError, LLMRateLimitError, LLMConnectionError))
        or type(error) is LLMProviderError
    )


def _deferral(task: str, reason: str, delay: float) -> LLMAdmissionDeferred:
    tally = _request_tally.get()
    if tally is not None:
        tally.deferred += 1
        tally.retry_at = max(tally.retry_at, time.monotonic() + delay)
    logger.info("Groq admission task=%s outcome=deferred reason=%s retry_after_seconds=%.3f", task, reason, delay)
    return LLMAdmissionDeferred("Document provider capacity is temporarily unavailable.", retry_after=delay)


def _run_before_deadline(operation: Callable[[], Result], deadline: float, task: str) -> Result:
    control = _DispatchControl(deadline)
    control.check()
    if not _PROVIDER_SLOTS.acquire(blocking=False):
        raise _deferral(task, "concurrency", 1)
    token = _dispatch_control.set(control)
    try:
        future = _PROVIDER_POOL.submit(copy_context().run, operation)
    except BaseException:
        _PROVIDER_SLOTS.release()
        raise
    finally:
        _dispatch_control.reset(token)
    future.add_done_callback(lambda _: _PROVIDER_SLOTS.release())
    try:
        while True:
            control.check()
            done, _ = wait((future,), timeout=min(0.05, max(0.0, deadline - time.monotonic())))
            if done:
                control.check()
                return future.result()
    finally:
        with control.lock:
            control.stopped = True
        future.cancel()


def _safe_provider_error_code(error: APIStatusError) -> str | None:
    if not isinstance(error.body, dict):
        return None
    details = error.body.get("error")
    code = (details if isinstance(details, dict) else error.body).get("code")
    if isinstance(code, str) and code in _LOGGABLE_PROVIDER_CODES:
        return code
    return None


def _log_provider_status_error(error: APIStatusError) -> None:
    code = _safe_provider_error_code(error)
    logger.error(
        "Groq provider status error: exception_class=%s http_status=%s%s",
        type(error).__name__,
        error.status_code,
        f" provider_code={code}" if code else "",
    )


def structured_response_format(schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}


def request_structured(
    *,
    system_prompt: str,
    data: dict[str, Any],
    schema_name: str,
    schema: dict[str, Any],
    max_completion_tokens: int,
    max_input_bytes: int | None = None,
    reasoning_effort: str | None = None,
    timeout_seconds: float | None = None,
) -> str:
    """Request one strict-schema completion with no SDK retries."""
    timeout = GROQ_REQUEST_TIMEOUT_SECONDS if timeout_seconds is None else timeout_seconds
    if _dispatch_control.get() is None:
        return _run_before_deadline(
            lambda: request_structured(
                system_prompt=system_prompt, data=data, schema_name=schema_name, schema=schema,
                max_completion_tokens=max_completion_tokens, max_input_bytes=max_input_bytes,
                reasoning_effort=reasoning_effort, timeout_seconds=timeout,
            ),
            time.monotonic() + timeout, schema_name,
        )
    control = _dispatch_control.get()
    assert control is not None
    control.check()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
    if not api_key or not model:
        raise LLMConfigurationError("Groq configuration is missing.")

    prompt_data = json.dumps(data, ensure_ascii=False)
    response_format = structured_response_format(schema_name, schema)
    serialized = system_prompt + prompt_data + json.dumps(response_format)
    if max_input_bytes is not None and len(serialized.encode("utf-8")) > max_input_bytes:
        raise LLMInputLimitError("The structured request exceeds its input budget.")

    estimate = estimate_input_tokens(serialized)
    quota = _QUOTA
    try:
        reservation, reason, delay = quota.reserve(
            estimate, max_completion_tokens, deadline=control.deadline, check=control.check,
        )
    except QuotaCoordinationError:
        control.check()
        raise _deferral(schema_name, "coordination_unavailable", 5) from None
    except ValueError:
        raise LLMConfigurationError("Groq quota configuration is invalid. Check the scope and allowances.") from None
    if reservation is None:
        assert reason is not None
        if delay == 0:
            logger.info("Groq admission task=%s model=%s outcome=oversized reason=%s "
                        "estimated_input=%d max_completion=%d", schema_name, model, reason, estimate,
                        max_completion_tokens)
            raise LLMQuotaExceededError("The request exceeds the configured provider allowance.")
        raise _deferral(schema_name, reason, delay)

    logger.info("Groq admission task=%s model=%s outcome=reserved estimated_input=%d "
                "max_completion=%d reserved_tokens=%d", schema_name, model, estimate,
                max_completion_tokens, reservation.total)
    options = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
    dispatched = False
    tally = _request_tally.get()
    usage = None
    started = time.monotonic()
    error_class = None
    try:
        control.check()
        with Groq(
            api_key=api_key, timeout=min(timeout, control.deadline - time.monotonic()), max_retries=0,
        ) as client:
            create = client.chat.completions.create
            with control.lock:
                control.check()
                if tally is not None:
                    tally.count += 1
                    tally.estimated_prompt_tokens += estimate
                dispatched = True
            response = create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_data},
                ],
                response_format=response_format,
                temperature=0,
                max_completion_tokens=max_completion_tokens,
                **options,
            )
            usage = getattr(response, "usage", None)
    except LLMError as error:
        error_class = type(error).__name__
        raise
    except GroqError as error:
        classified = _classify_sdk_error(error, schema_name, quota)
        error_class = type(classified).__name__
        if tally is not None and classified.retry_after is not None:
            tally.retry_at = max(tally.retry_at, time.monotonic() + classified.retry_after)
        raise classified from None
    finally:
        try:
            quota.settle(reservation, dispatched=dispatched, usage=usage)
        except QuotaCoordinationError:
            logger.warning("Groq quota settlement unavailable task=%s dispatched=%s", schema_name, dispatched)
        actual_total = getattr(usage, "total_tokens", None)
        if tally is not None and type(actual_total) is int and actual_total >= 0:
            tally.actual_total_tokens += actual_total
            tally.usage_reports += 1
        logger.info("Groq outcome task=%s model=%s dispatched=%s duration_seconds=%.3f "
                    "error=%s actual_prompt=%s actual_completion=%s actual_total=%s",
                    schema_name, model, dispatched, time.monotonic() - started, error_class,
                    getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None),
                    getattr(usage, "total_tokens", None))

    choices = getattr(response, "choices", None)
    finish_reason = getattr(choices[0], "finish_reason", None) if choices else None
    if finish_reason == "length":
        logger.info("Groq completion task=%s error=LLMTruncatedResponseError", schema_name)
        raise LLMTruncatedResponseError("Groq reached the completion token limit.")
    if finish_reason != "stop":
        logger.info("Groq completion task=%s error=incomplete", schema_name)
        raise LLMResponseError("Groq did not return a completed response.")
    content = getattr(getattr(choices[0], "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        logger.info("Groq completion task=%s error=empty", schema_name)
        raise LLMResponseError("Groq returned empty structured content.")
    return content


def _register_cooldown(quota: ProviderQuota | SharedProviderQuota, error: APIStatusError, task: str) -> float:
    delay = retry_delay(error.response.headers)
    try:
        return quota.cooldown(delay)
    except QuotaCoordinationError:
        logger.warning("Groq shared cooldown publication unavailable task=%s", task)
        return delay


def _classify_sdk_error(error: GroqError, task: str, quota: ProviderQuota | SharedProviderQuota) -> LLMError:
    if isinstance(error, APITimeoutError):
        return LLMTimeoutError("The Groq request timed out.")
    if isinstance(error, APIConnectionError):
        return LLMConnectionError("The Groq connection failed.")
    if isinstance(error, APIStatusError):
        _log_provider_status_error(error)
        if isinstance(error, RateLimitError) or error.status_code == 429:
            delay = _register_cooldown(quota, error, task)
            logger.warning("Groq rate limit task=%s retry_after_seconds=%.3f", task, delay)
            return LLMRateLimitError("Groq rate-limited the request.", retry_after=delay)
        code = _safe_provider_error_code(error)
        if error.status_code in {401, 403} or code == "invalid_api_key":
            return LLMAuthenticationError("Groq credentials or model permissions were rejected.")
        if code == "context_length_exceeded":
            return LLMInputLimitError("Groq rejected the request length.")
        if code == "json_validate_failed":
            _log_failed_generation_shape(error, task)
            return LLMProviderJSONError("Groq could not produce schema-valid output.")
        if 400 <= error.status_code < 500 and error.status_code not in {408, 409}:
            return LLMProviderRejectedError("Groq rejected the request.")
        delay = None
        if error.response.headers.get("retry-after") is not None:
            delay = _register_cooldown(quota, error, task)
            logger.info("Groq cooldown task=%s retry_after_seconds=%.3f", task, delay)
        if error.status_code == 408:
            return LLMTimeoutError("The Groq request timed out.", retry_after=delay)
        return LLMProviderError("Groq could not serve the request.", retry_after=delay)
    return LLMProviderRejectedError("The Groq SDK rejected the request.")


def _provider_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Keep structural keywords for Groq. Local Pydantic enforces value bounds."""
    structural = {"type", "required", "additionalProperties", "$ref", "enum", "anyOf", "items"}
    result = {key: value for key, value in schema.items() if key in structural}
    for key in ("$defs", "properties"):
        if key in schema:
            result[key] = {
                name: _provider_schema(definition) for name, definition in schema[key].items()
            }
    if "const" in schema:
        result["enum"] = [schema["const"]]
    if result.get("type") == "object":
        if result.get("additionalProperties", False) is not False:
            raise LLMConfigurationError("Structured provider schemas require closed objects.")
        result["additionalProperties"] = False
        result["required"] = list(result.get("properties", {}))
    if "anyOf" in result:
        result["anyOf"] = [_provider_schema(option) for option in result["anyOf"]]
    if "items" in result:
        result["items"] = _provider_schema(result["items"])
    return result


class _DuplicateJSONKeyError(ValueError):
    """Duplicate keys cannot be safely interpreted."""


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _DuplicateJSONKeyError("Structured responses must use unique JSON keys.")
    return result


def _invalid_json_constant(_: str) -> None:
    raise ValueError("Structured responses must use finite JSON numbers.")


def parse_response_json(content: str) -> Any:
    """Reject duplicate keys, nonstandard constants, and malformed JSON."""
    try:
        return json.loads(
            content, object_pairs_hook=_unique_json_object, parse_constant=_invalid_json_constant,
        )
    except (ValueError, RecursionError) as error:
        logger.info("Groq JSON parsing failed error_class=%s", type(error).__name__)
        raise LLMJSONParseError("Groq returned invalid structured JSON.") from None


def _log_failed_generation_shape(error: APIStatusError, schema_name: str) -> None:
    """Diagnose rejected output without printing or accepting its private content."""
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("error")
    details = details if isinstance(details, dict) else body
    generated = details.get("failed_generation")
    if not isinstance(generated, str):
        shape = "unavailable"
    elif len(generated) > 64_000:
        shape = "over_diagnostic_limit"
    else:
        try:
            parsed = json.loads(generated, object_pairs_hook=_unique_json_object)
            shape = "json_object" if isinstance(parsed, dict) else "json_non_object"
        except _DuplicateJSONKeyError:
            shape = "duplicate_keys"
        except (ValueError, RecursionError):
            shape = "invalid_json"
    logger.warning("Groq rejected generation: task=%s shape=%s", schema_name, shape)


# Only static, source-reviewed messages may be logged. Never log raw Pydantic input.
_SAFE_VALIDATION_MESSAGES = frozenset({
    'A between filter requires two bounds.',
    'A found field requires one normalized sourced value.',
    'A page range must be in ascending order.',
    'A quote must contain source text.',
    'Aggregation intent requires a value aggregation.',
    'An identified document needs a category and type.',
    'An unknown classification must use null for category and type.',
    'Boolean fields do not support ordering filters.',
    'Budget-limited ranges must be ordered within the document.',
    'Budget-limited ranges must refer to incomplete pages.',
    'Clarification status requires a clarification prompt.',
    'Comparison intent requires comparison criteria.',
    'Comparison must reference a field or aggregate result.',
    'Complete aggregation requires an aggregate result.',
    'Contains requires a textual field.',
    'Continuation status requires an opaque continuation token.',
    'Counting intent requires a count specification.',
    'Counting rows requires the kind of record to count.',
    'Coverage status must match the examined pages and failures.',
    'Equality comparisons require a named field or aggregate result.',
    "Evidence must refer to examined text in the profile's version.",
    'Evidence offsets must span the quote.',
    'Fact retrieval and extraction require requested fields.',
    'Failures must refer to pages within the document.',
    'Field and aggregate result names must be distinct.',
    'Filtering intent requires a declared filter.',
    'Identify document membership requirements for a complete subset.',
    'Listing records requires requested fields.',
    'Numeric comparisons require a named field or aggregate result.',
    'Numeric comparisons require comparable numeric values.',
    'Numeric output requires one ungrouped result.',
    'Page coverage must account for every relevant page.',
    'Page coverage must partition the relevant page range.',
    'Query intents must be distinct and unknown must stand alone.',
    'Record evidence must remain in its source version.',
    'Requirements must reference declared fields or sortable results.',
    'Sections must refer to examined text.',
    'Sum and average require numeric or duration fields.',
    'The fact value must appear verbatim in its source quote.',
    'This filter requires one value.',
    'Value aggregations require a field.',
})


def _safe_validation_rule(item: dict[str, Any]) -> str:
    message = item.get("msg", "")
    if isinstance(message, str) and message.startswith("Value error, "):
        message = message[len("Value error, "):]
    return message if isinstance(message, str) and message in _SAFE_VALIDATION_MESSAGES else "unclassified"


def request_model(
    response_model: type[ResponseModel],
    *,
    system_prompt: str,
    data: dict[str, Any],
    schema_name: str,
    max_input_bytes: int,
    max_completion_tokens: int,
    max_response_bytes: int,
    reasoning_effort: str | None = None,
    timeout_seconds: float | None = None,
) -> ResponseModel:
    """Request a completion and validate it locally before returning it."""
    content = request_structured(
        system_prompt=system_prompt,
        data=data,
        schema_name=schema_name,
        schema=_provider_schema(response_model.model_json_schema()),
        max_input_bytes=max_input_bytes,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
    )
    try:
        if len(content) > max_response_bytes or len(content.encode("utf-8")) > max_response_bytes:
            raise LLMOutputLimitError("The structured response exceeds its output budget.")
        # Pydantic validates JSON directly for strict tuple and scalar types.
        # Check for duplicate keys first, since its decoder accepts the last value.
        parse_response_json(content)
        return response_model.model_validate_json(content, strict=True)
    except ValidationError as error:
        validation_errors = error.errors(
            include_input=False,
            include_context=False,
            include_url=False,
        )
        logger.error(
            "Groq response validation failed: task=%s "
            "response_model=%s error_count=%d error_types=%s rules=%s",
            schema_name,
            response_model.__name__,
            error.error_count(),
            [item["type"] for item in validation_errors[:10]],
            [_safe_validation_rule(item) for item in validation_errors[:10]],
        )
        raise LLMSemanticError("Groq returned invalid structured content.") from None


def request_model_before_deadline(
    response_model: type[ResponseModel],
    *,
    deadline: float,
    system_prompt: str,
    data: dict[str, Any],
    schema_name: str,
    max_input_bytes: int,
    max_completion_tokens: int,
    max_response_bytes: int,
    reasoning_effort: str | None = None,
) -> ResponseModel:
    """Bound the complete call by the caller's original deadline."""
    return _run_before_deadline(
        lambda: request_model(
            response_model, system_prompt=system_prompt, data=data, schema_name=schema_name,
            max_input_bytes=max_input_bytes, max_completion_tokens=max_completion_tokens,
            max_response_bytes=max_response_bytes, reasoning_effort=reasoning_effort,
            timeout_seconds=min(GROQ_REQUEST_TIMEOUT_SECONDS, max(0.0, deadline - time.monotonic())),
        ),
        deadline, schema_name,
    )
