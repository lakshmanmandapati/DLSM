"""Offline regression checks for the Phase 8A provider stability patch."""

import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel

from document_agent.processing import llm_client, provider_quota, research
from document_agent.processing import shared_provider_quota


class ExampleResponse(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def synthetic_configuration(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")


def _request_arguments():
    return dict(
        system_prompt="Return a JSON object.", data={}, schema_name="test_response",
        max_input_bytes=4096, max_completion_tokens=128, max_response_bytes=4096,
    )


def test_active_cooldown_blocks_sdk_dispatch_and_expiry_allows_it(monkeypatch):
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content='{"answer":"ok"}'),
    )]))

    @contextmanager
    def client(**kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "Groq", client)
    llm_client._QUOTA.cooldown(20)
    with llm_client.count_provider_requests() as tally:
        with pytest.raises(llm_client.LLMRateLimitError):
            llm_client.request_model(ExampleResponse, **_request_arguments())
        assert tally.count == 0
        create.assert_not_called()
        llm_client._QUOTA._cooldown_until = time.monotonic() - 1
        assert llm_client.request_model(ExampleResponse, **_request_arguments()).answer == "ok"
        assert tally.count == 1
    assert create.call_count == 1


@pytest.mark.parametrize("header", [None, "bad", "nan", "inf", "-5"])
def test_invalid_retry_header_has_bounded_default(header):
    assert provider_quota.retry_delay({"retry-after": header}) == 60


def test_duplicate_json_keys_are_still_rejected(monkeypatch):
    monkeypatch.setattr(llm_client, "request_structured", lambda **kwargs: '{"answer":"a","answer":"b"}')
    with pytest.raises(llm_client.LLMResponseError):
        llm_client.request_model(ExampleResponse, **_request_arguments())


def test_executor_propagates_request_tally(monkeypatch):
    @contextmanager
    def client(**kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content='{"answer":"ok"}'),
            )]),
        )))

    monkeypatch.setattr(llm_client, "Groq", client)
    with llm_client.count_provider_requests() as tally:
        result = llm_client.request_model_before_deadline(
            ExampleResponse, deadline=time.monotonic() + 5, **_request_arguments(),
        )
        assert result.answer == "ok"
        assert tally.count == 1


def test_repeated_rate_limits_preserve_unprocessed_cursor(monkeypatch):
    run = SimpleNamespace(issue=Mock(), provider_stopped=False)
    doc = SimpleNamespace(page=3, offset=240, failures_at_cursor=1, extraction_incomplete=False)
    advance = Mock()
    monkeypatch.setattr(research, "_advance", advance)
    for _ in range(3):
        assert research._extraction_failed(run, doc, llm_client.LLMRateLimitError("limited"), (object(),))
    advance.assert_not_called()
    assert doc.page == 3 and doc.offset == 240 and doc.failures_at_cursor == 1
    assert doc.extraction_incomplete is False
    assert run.provider_stopped is False
    assert run.issue.call_count == 3


@pytest.mark.parametrize("kind", ["database", "oversized", "configuration"])
def test_shared_admission_never_falls_back_to_local_dispatch(monkeypatch, kind):
    from sqlalchemy.exc import OperationalError

    def unavailable():
        raise OperationalError(None, {}, RuntimeError("private connection details"))

    monkeypatch.setattr(shared_provider_quota, "session_scope", unavailable)
    monkeypatch.setattr(llm_client, "_QUOTA", shared_provider_quota.SharedProviderQuota())
    monkeypatch.setenv("GROQ_QUOTA_SCOPE", "test-organization")
    for dimension, *_ in provider_quota._LIMITS:
        monkeypatch.setenv(f"GROQ_SHARED_{dimension}", "0")
    monkeypatch.setenv("GROQ_SHARED_TPM", {"database": "99999", "oversized": "1", "configuration": "0"}[kind])
    error_type = {
        "database": llm_client.LLMAdmissionDeferred,
        "oversized": llm_client.LLMQuotaExceededError,
        "configuration": llm_client.LLMConfigurationError,
    }[kind]
    create = Mock()
    _mock_create(monkeypatch, create)
    with llm_client.count_provider_requests() as tally:
        with pytest.raises(error_type) as exc:
            llm_client.request_model(ExampleResponse, **_request_arguments())
    assert tally.count == 0 and tally.deferred == int(kind == "database")
    assert "private connection details" not in str(exc.value)
    create.assert_not_called()


def test_shared_admission_rechecks_cancellation_after_database_wait(monkeypatch):
    from contextlib import contextmanager
    from threading import Event

    cancelled = Event()
    quota = shared_provider_quota.SharedProviderQuota()

    @contextmanager
    def locked_scope(scope, allowances):
        cancelled.set()
        yield None, 0, 0

    monkeypatch.setattr(quota, "_locked_scope", locked_scope)
    monkeypatch.setattr(llm_client, "_QUOTA", quota)
    monkeypatch.setenv("GROQ_QUOTA_SCOPE", "test-organization")
    monkeypatch.setenv("GROQ_SHARED_RPM", "1")
    create = Mock()
    _mock_create(monkeypatch, create)
    with llm_client.cancel_provider_on(cancelled), llm_client.count_provider_requests() as tally:
        with pytest.raises(llm_client.LLMCancelledError):
            llm_client.request_model(ExampleResponse, **_request_arguments())
    assert tally.count == 0
    create.assert_not_called()


def test_static_validation_messages_are_allowlisted():
    assert llm_client._safe_validation_rule({"msg": "Value error, Counting intent requires a count specification."}) == (
        "Counting intent requires a count specification."
    )
    assert llm_client._safe_validation_rule({"msg": "Value error, confidential arbitrary input"}) == "unclassified"


def test_provider_429_registers_cooldown_without_retry(monkeypatch):
    import httpx
    request = httpx.Request("POST", "https://api.groq.com/")
    error = llm_client.RateLimitError(
        "synthetic rate limit",
        response=httpx.Response(429, request=request, headers={"Retry-After": "13"}),
        body={"error": {"code": "rate_limit_exceeded"}},
    )
    create = Mock(side_effect=error)

    @contextmanager
    def client(**kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "Groq", client)
    with pytest.raises(llm_client.LLMRateLimitError):
        llm_client.request_model(ExampleResponse, **_request_arguments())
    with pytest.raises(llm_client.LLMRateLimitError):
        llm_client.request_model(ExampleResponse, **_request_arguments())
    assert create.call_count == 1


def test_rejected_generation_diagnostics_do_not_log_private_output(caplog):
    error = SimpleNamespace(body={"error": {"failed_generation": '{"secret":"first","secret":"second"}'}})
    llm_client._log_failed_generation_shape(error, "test_response")
    assert "shape=duplicate_keys" in caplog.text
    assert "secret" not in caplog.text and "first" not in caplog.text and "second" not in caplog.text


def _mock_create(monkeypatch, create):
    @contextmanager
    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "Groq", client)


def _completion(content='{"answer":"ok"}', *, reason="stop", usage=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason=reason, message=SimpleNamespace(content=content),
    )], usage=usage)


def test_local_windows_reject_oversized_and_incorrect_configuration(monkeypatch):
    create = Mock(return_value=_completion())
    _mock_create(monkeypatch, create)
    monkeypatch.setenv("GROQ_LOCAL_TPM", "128")
    with llm_client.count_provider_requests() as tally:
        with pytest.raises(llm_client.LLMQuotaExceededError):
            llm_client.request_model(ExampleResponse, **_request_arguments())
        monkeypatch.setenv("GROQ_LOCAL_TPM", "-1")
        with pytest.raises(llm_client.LLMConfigurationError):
            llm_client.request_model(ExampleResponse, **_request_arguments())
    assert tally.count == tally.deferred == 0
    create.assert_not_called()


def test_reservation_charges_actual_overrun_and_keeps_unknown_or_lower_usage(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(provider_quota, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setenv("GROQ_LOCAL_TPM", "100")
    monkeypatch.setenv("GROQ_LOCAL_RPD", "2")
    quota = provider_quota.ProviderQuota()

    first, _, _ = quota.reserve(30, 20)
    quota.settle(first, dispatched=True, usage=SimpleNamespace(
        prompt_tokens=60, completion_tokens=2, total_tokens=62,
    ))
    assert first.total == 80
    assert quota.reserve(20, 1) == (None, "tpm", 60)
    second, _, _ = quota.reserve(10, 10)
    quota.settle(second, dispatched=True, usage=None)
    assert second.total == 20

    clock.now += 61
    assert quota.reserve(10, 10) == (None, "rpd", 86_339)
    clock.now += 86_340
    admitted, _, _ = quota.reserve(10, 10)
    assert admitted.total == 20
    quota.settle(admitted, dispatched=False, usage=None)
    assert admitted not in quota._reservations


def test_in_flight_dispatch_reserves_quota_before_another_task_can_send(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    started = Event()
    release = Event()

    def send(**kwargs):
        started.set()
        assert release.wait(2)
        return _completion()

    create = Mock(side_effect=send)
    _mock_create(monkeypatch, create)
    monkeypatch.setenv("GROQ_LOCAL_RPM", "1")
    with ThreadPoolExecutor(max_workers=1) as caller:
        running = caller.submit(llm_client.request_model, ExampleResponse, **_request_arguments())
        try:
            assert started.wait(2)
            with llm_client.count_provider_requests() as tally:
                with pytest.raises(llm_client.LLMAdmissionDeferred) as outcome:
                    llm_client.request_model(ExampleResponse, **{
                        **_request_arguments(), "schema_name": "other_consumer",
                    })
            assert outcome.value.retry_after > 0
            assert (tally.count, tally.deferred) == (0, 1)
            assert create.call_count == 1
        finally:
            release.set()
        assert running.result().answer == "ok"


def test_expired_deadline_and_pending_cancellation_do_not_dispatch(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    entering = Event()
    release = Event()
    closed = Event()
    cancelled = Event()
    create = Mock(return_value=_completion())
    monkeypatch.setenv("GROQ_LOCAL_RPM", "1")

    @contextmanager
    def client(**kwargs):
        entering.set()
        assert release.wait(2)
        try:
            yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        finally:
            closed.set()

    def request():
        with llm_client.cancel_provider_on(cancelled), llm_client.count_provider_requests() as tally:
            with pytest.raises(llm_client.LLMCancelledError):
                llm_client.request_model(ExampleResponse, **_request_arguments())
        return tally

    monkeypatch.setattr(llm_client, "Groq", client)
    with pytest.raises(llm_client.LLMDeadlineError):
        llm_client.request_model_before_deadline(
            ExampleResponse, deadline=time.monotonic() - 1, **_request_arguments(),
        )
    assert not entering.is_set()
    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(request)
        try:
            assert entering.wait(2)
            cancelled.set()
            assert pending.result(timeout=2).count == 0
        finally:
            release.set()
        assert closed.wait(2)
    create.assert_not_called()


def test_rate_limit_uses_exhausted_dimension_reset_and_counts_actual_dispatch(monkeypatch):
    import httpx

    request = httpx.Request("POST", "https://api.groq.com/")
    create = Mock(side_effect=llm_client.RateLimitError(
        "synthetic", body={},
        response=httpx.Response(429, request=request, headers={
            "Retry-After": "2", "x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "1m2.5s", "x-ratelimit-remaining-requests": "10",
            "x-ratelimit-reset-requests": "24h",
        }),
    ))
    _mock_create(monkeypatch, create)
    with llm_client.count_provider_requests() as tally:
        with pytest.raises(llm_client.LLMRateLimitError) as outcome:
            llm_client.request_model(ExampleResponse, **_request_arguments())
        assert outcome.value.retry_after == 62.5
        assert not isinstance(outcome.value, llm_client.LLMAdmissionDeferred)
        with pytest.raises(llm_client.LLMAdmissionDeferred):
            llm_client.request_model(ExampleResponse, **_request_arguments())
    assert (tally.count, tally.deferred) == (1, 1)


@pytest.mark.parametrize(("status", "body", "kind"), [
    (400, {"error": {"code": "json_validate_failed"}}, llm_client.LLMProviderJSONError),
    (400, {}, llm_client.LLMProviderRejectedError),
    (401, {}, llm_client.LLMAuthenticationError),
    (503, {}, llm_client.LLMProviderError),
])
def test_sdk_failures_are_classified_without_transport_retries(monkeypatch, status, body, kind):
    import httpx

    request = httpx.Request("POST", "https://api.groq.com/")
    create = Mock(side_effect=llm_client.APIStatusError(
        "synthetic", response=httpx.Response(status, request=request), body=body,
    ))
    _mock_create(monkeypatch, create)
    with pytest.raises(kind) as outcome:
        llm_client.request_model(ExampleResponse, **_request_arguments())
    assert type(outcome.value) is kind
    assert create.call_count == 1


@pytest.mark.parametrize(("content", "finish", "kind"), [
    ('{"answer":"a","answer":"b"}', "stop", llm_client.LLMJSONParseError),
    ('{"answer":NaN}', "stop", llm_client.LLMJSONParseError),
    ('{"answer":3}', "stop", llm_client.LLMSemanticError),
    ("", "stop", llm_client.LLMResponseError),
    ('{"answer":', "length", llm_client.LLMTruncatedResponseError),
])
def test_invalid_completion_shapes_keep_their_classification(monkeypatch, content, finish, kind):
    create = Mock(return_value=_completion(content, reason=finish))
    _mock_create(monkeypatch, create)
    with pytest.raises(kind) as outcome:
        llm_client.request_model(ExampleResponse, **_request_arguments())
    assert type(outcome.value) is kind
    assert create.call_count == 1


def test_effective_schemas_have_closed_required_objects_and_resolvable_refs():
    from document_agent.processing import answer_generation, document_profile, dynamic_extraction, query_understanding

    def check(node, root):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False
            assert set(node["required"]) == set(node.get("properties", {}))
        if "$ref" in node:
            assert node["$ref"].startswith("#/$defs/")
            assert node["$ref"].split("/")[-1] in root["$defs"]
        for child in (*node.get("properties", {}).values(), *node.get("$defs", {}).values(),
                      *node.get("anyOf", ())):
            check(child, root)
        if "items" in node:
            check(node["items"], root)

    for model in (
        query_understanding._QueryInterpretation, document_profile.BatchUnderstanding,
        dynamic_extraction.ExtractionResponse, answer_generation.AssociationReview,
        answer_generation.ClaimDraft, answer_generation.ClaimReview,
    ):
        schema = llm_client._provider_schema(model.model_json_schema())
        check(schema, schema)


def test_sdk_debug_never_logs_private_request_options(monkeypatch, caplog):
    import logging

    import httpx
    from groq import Groq

    def reply(request):
        assert b"private synthetic prompt" in request.content
        return httpx.Response(200, json={
            "id": "synthetic", "created": 1, "model": "openai/gpt-oss-20b",
            "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"answer":"private synthetic answer"}'}}],
        })

    def client(**kwargs):
        return Groq(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(reply)))

    monkeypatch.setattr(llm_client, "Groq", client)
    with caplog.at_level(logging.DEBUG, logger="groq._base_client"):
        result = llm_client.request_model(ExampleResponse, **{
            **_request_arguments(), "system_prompt": "private synthetic prompt",
        })
    assert result.answer == "private synthetic answer"
    assert "private synthetic" not in caplog.text and "synthetic-key" not in caplog.text


def test_cancelled_in_flight_request_keeps_its_reservation(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    dispatched, release, cancelled = Event(), Event(), Event()
    monkeypatch.setenv("GROQ_LOCAL_RPM", "1")

    def create(**kwargs):
        dispatched.set()
        assert release.wait(2)
        return _completion()

    _mock_create(monkeypatch, Mock(side_effect=create))

    def submit():
        with llm_client.cancel_provider_on(cancelled), llm_client.count_provider_requests() as tally:
            with pytest.raises(llm_client.LLMCancelledError):
                llm_client.request_model(ExampleResponse, **_request_arguments())
        return tally.count

    with ThreadPoolExecutor(max_workers=1) as caller:
        pending = caller.submit(submit)
        try:
            assert dispatched.wait(2)
            cancelled.set()
            assert pending.result(timeout=2) == 1
            with pytest.raises(llm_client.LLMAdmissionDeferred):
                llm_client.request_model(ExampleResponse, **_request_arguments())
        finally:
            release.set()
