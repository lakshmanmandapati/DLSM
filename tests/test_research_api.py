"""Exercise the public API with real planning and answers over synthetic sources."""

from contextlib import contextmanager
import json
from threading import Event, Lock
import time
from types import SimpleNamespace
from uuid import uuid4

from fastapi import Header, HTTPException
from fastapi.testclient import TestClient
import pytest
from sqlalchemy.exc import SQLAlchemyError

from document_agent.api import app, application, research_routes, research_runs
from document_agent.api.research_runs import MAX_ACTIVE, MAX_EVENTS, MAX_QUEUED, ResearchCoordinator, RunError
from document_agent.auth import AuthenticatedPrincipal
from document_agent.db.db_models import UserModel, UserSessionModel
from document_agent.processing import llm_client, research_plan
from document_agent.processing.research_plan import ResearchBudget
from test_answer_intelligence import AnswerTools, _fact, _labeled_extraction, workspace
from test_research_execution import library, provider, understanding
from test_research_planning import provider_query

OWNER = {"Authorization": "Bearer test-owner"}
OTHER = {"Authorization": "Bearer test-other"}
TERMINAL = {"awaiting_continuation", "completed", "failed", "cancelled", "interrupted"}


def test_missing_checkpoint_schema_returns_actionable_migration_error():
    database_error = RuntimeError("database detail is intentionally hidden")
    database_error.orig = SimpleNamespace(sqlstate="42P01")

    result = research_runs._checkpoint_storage_error(database_error)

    assert result.code == "research_storage_schema_missing"
    assert result.status == 503
    assert "migrations" in str(result)
    assert "database detail" not in str(result)


def fake_principal(authorization: str | None = Header(default=None)) -> AuthenticatedPrincipal:
    owner = {OWNER["Authorization"]: 7, OTHER["Authorization"]: 8}.get(authorization)
    if owner is None:
        raise HTTPException(status_code=401)
    return AuthenticatedPrincipal(
        user=UserModel(id=owner, username="research-tester"),
        session=UserSessionModel(id=owner + 100, user_id=owner),
    )


@pytest.fixture
def api_workspace(monkeypatch, workspace):
    workspace.owner_sessions = {7: 107, 8: 108}
    workspace.intent = _fact()
    workspace.library.data = {
        (1, 11): (["Balance 🚀.\nAsset A | Amount: USD 9007199254740993.01."], "Historical register.txt"),
        (1, 12): (["Asset A | Amount: USD 1.00."], "Current register.txt"),
        (2, 22): (["OTHER OWNER DATA"], "Other.txt"),
    }
    workspace.library.owners[2] = 8
    workspace.workspace_proof_checks = 0

    @contextmanager
    def local_session():
        yield object()

    def resolve(*, owner_id, document_ids, pinned_versions, **restrictions):
        eligible = [k for k in workspace.library.data if workspace.library.owners.get(k[0], 7) == owner_id]
        pinned_documents = {d for d, _ in pinned_versions}
        selected = [k for k in pinned_versions if k in eligible]
        for document in document_ids:
            if document not in pinned_documents:
                versions = [v for d, v in eligible if d == document]
                if versions:
                    selected.append((document, max(versions)))
        return tuple(SimpleNamespace(document_id=d, version_id=v) for d, v in selected)

    def request(model, **kwargs):
        if kwargs["schema_name"] == "query_understanding":
            return model.model_validate_json(json.dumps(provider_query(workspace.intent)))
        return _labeled_extraction(model, **kwargs)

    def scoped_tools(scope, deadline):
        workspace.workspace_proof_checks += 1
        return AnswerTools(workspace.library, scope, deadline)

    def exact_source(owner, document, version, page, offset):
        row = workspace.library.data.get((document, version))
        if row is None or workspace.library.owners.get(document, 7) != owner or page > len(row[0]):
            raise RunError(404, "source_not_found", "The requested document version and page are unavailable.")
        pages, name = row
        content = pages[page - 1]
        return research_routes.ResearchPageWindow(
            document_id=document, document_name=name, version_id=version, version_number=version - 10,
            page_number=page, status="extracted", offset=min(offset, len(content)),
            total_characters=len(content), text=content[offset:offset + research_routes.MAX_WINDOW],
        )

    coordinator = ResearchCoordinator(enforce_single_process=False)
    monkeypatch.setitem(app.dependency_overrides, research_routes.get_research_coordinator, lambda: coordinator)
    monkeypatch.setitem(app.dependency_overrides, application.get_current_principal, fake_principal)
    monkeypatch.setattr(research_plan, "session_scope", local_session)
    monkeypatch.setattr(research_plan, "resolve_owned_research_versions", resolve)
    monkeypatch.setattr(research_plan, "get_version_intelligence",
                        lambda request, session: workspace.library.profiles.get((request.document_id, request.version_id)))
    def worker_principal(owner, sid):
        if workspace.owner_sessions.get(owner) == sid:
            return fake_principal((OWNER if owner == 7 else OTHER)["Authorization"])
        return None

    monkeypatch.setattr(research_runs, "_worker_principal", worker_principal)
    monkeypatch.setattr(research_runs, "ResearchTools", scoped_tools)
    monkeypatch.setattr(research_routes, "exact_page", exact_source)
    workspace.provider.respond = request
    workspace.client = TestClient(app)
    workspace.coordinator = coordinator
    yield workspace
    workspace.client.close()
    coordinator.close()


def submit(client, *, headers=OWNER, key=None, **payload):
    if key:
        headers = dict(headers, **{"Idempotency-Key": str(key)})
    response = client.post("/documents/research", headers=headers, json={
        "question": "What is the reported amount?", **payload,
    })
    assert response.status_code == 202, response.text
    return response.json(), response.headers["Location"]


def wait_for(client, path, states=TERMINAL, headers=OWNER):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        state = response.json()
        if state["state"] in states:
            return state
        time.sleep(0.012)
    pytest.fail(f"Run failed to reach {states}. Last status was {state}.")


def action(client, path, command, revision, headers=OWNER):
    return client.post(f"{path}/{command}", headers=headers, json={"revision": revision})


def test_public_pipeline_resolves_pinned_version_and_reauthorizes_citation(api_workspace):
    client = api_workspace.client
    pin = {"document_id": 1, "version_id": 11}
    initial, path = submit(
        client, document_ids=[1], pinned_versions=[pin],
        restrictions={"file_types": ["TXT"], "exclude_archived": True},
    )
    assert initial["state"] == "queued"
    state = wait_for(client, path)
    assert state["state"] == "completed" and state["answer_status"] == "complete"
    events = client.get(f"{path}/events?limit=2", headers=OWNER).json()
    assert events["has_more"] and [event["sequence"] for event in events["events"]] == [1, 2]
    later = client.get(f"{path}/events?after={events['next_after']}", headers=OWNER).json()
    kinds = [event["kind"] for event in later["events"]]
    assert {"question_understood", "scope_resolved", "batch_extracted",
            "evidence_validation_completed", "answer_prepared", "research_completed"} <= set(kinds)
    assert all(event["sequence"] > events["next_after"] for event in later["events"])

    page = client.get(f"{path}/results", headers=OWNER)
    assert page.status_code == 200 and page.headers["Cache-Control"] == "no-store"
    body = page.json()
    assert body["columns"] == ["amount"]
    candidate = body["records"][0]["cells"][0]["candidates"][0]
    assert candidate["normalized"]["value"] == "9007199254740993.01"
    citation, = body["citations"]
    assert candidate["evidence_ids"] == [citation["evidence_id"]]
    assert citation["version_id"] == 11 and citation["start_offset"] == len("Balance 🚀.\n")
    serial = json.dumps(body)
    assert not any(key in serial for key in ("owner_id", "plan_fingerprint", "continuation", "source_fingerprint"))
    url = f"{path}/citations/{citation['evidence_id']}"
    source = client.get(url, headers=OWNER)
    assert source.status_code == 200
    assert source.json()["citation"]["quote"] in source.json()["text"]
    assert client.get("/documents/1/versions/11/pages/1", headers=OWNER).json()["version_id"] == 11
    assert client.get("/documents/1/versions/12/pages/1", headers=OWNER).json()["version_id"] == 12
    assert client.get("/documents/1/versions/22/pages/1", headers=OWNER).status_code == 404
    assert client.get("/documents/1/versions/11/pages/0", headers=OWNER).status_code == 422
    assert client.get("/documents/1/versions/11/pages/1", headers=OTHER).status_code == 404
    for endpoint in (path, f"{path}/events", f"{path}/results", url):
        assert client.get(endpoint, headers=OTHER).status_code == 404
        assert client.get(endpoint).status_code == 401
    for command in ("cancel", "continue", "next-page"):
        assert action(client, path, command, state["revision"], OTHER).status_code == 404
    api_workspace.library.data[(1, 11)] = (["DOCUMENT CHANGED"], "Historical register.txt")
    for endpoint in (f"{path}/results", url):
        error = client.get(endpoint, headers=OWNER)
        assert error.status_code == 409 and "DOCUMENT CHANGED" not in error.text
        assert error.json()["detail"]["code"] == "source_changed"
    api_workspace.library.owners[1] = 8
    assert client.get(f"{path}/results", headers=OWNER).json()["detail"]["code"] == "scope_changed"


def test_requests_guard_scope_and_replay_submission(api_workspace):
    client = api_workspace.client
    endpoint = "/documents/research"
    assert client.post(endpoint, json={"question": "Who?"}).status_code == 401
    for disallowed in (
        {"owner_id": 7}, {"budget": {"documents_per_batch": 100}}, {"document_ids": ["1"]},
        {"pinned_versions": [{"document_id": 1, "version_id": 11}], "document_ids": [2]},
        {"restrictions": {"file_types": ["ZIP"]}}, {"question": "   "},
    ):
        result = client.post(endpoint, headers=OWNER, json={"question": "Who?", **disallowed})
        assert result.status_code == 422 and "input" not in result.text
    key = uuid4()
    first, path = submit(client, key=key, document_ids=[2])
    _, replay_path = submit(client, key=key, document_ids=[2])
    assert path == replay_path
    assert client.post(endpoint, headers={**OWNER, "Idempotency-Key": str(key)},
                       json={"question": "A distinct question?"}).status_code == 409
    failure = wait_for(client, path)
    assert first["run_id"] == failure["run_id"]
    assert failure["state"] == "interrupted" and failure["error"]["code"] == "unauthorized"
    assert api_workspace.provider.calls == []
    _, other = submit(client, headers=OTHER, key=key, document_ids=[2])
    assert other != path


def test_public_continuation_and_pagination_do_not_expand_calculation_scope(api_workspace, monkeypatch):
    client = api_workspace.client
    monkeypatch.setattr(research_plan, "ResearchBudget", lambda: ResearchBudget(documents_per_batch=1, max_results=1))
    api_workspace.intent = understanding()
    api_workspace.library.data = {
        (d, 10 + d): ([f"Asset A | Amount: USD 0.{d}0."], f"Register {d}") for d in range(1, 4)
    }
    api_workspace.library.owners.clear()
    _, path = submit(client)
    paused = wait_for(client, path)
    assert paused["state"] == "awaiting_continuation" and paused["continuation"] == "research"
    preview = client.get(f"{path}/results?page=0", headers=OWNER).json()
    assert preview["presentation"] == "preview" and preview["status"] == "partial"
    assert preview["coverage"]["research"]["documents_evaluated"] == 2
    assert action(client, path, "next-page", paused["revision"]).status_code == 409
    resumed = action(client, path, "continue", paused["revision"])
    assert resumed.status_code == 202
    assert action(client, path, "continue", paused["revision"]).status_code == 202
    projected = wait_for(client, path, {"completed"})
    first = client.get(f"{path}/results?page=1", headers=OWNER).json()
    calculation, = first["calculations"]
    assert calculation["result"]["value"]["value"] == "0.60"
    assert calculation["result"]["support_count"] == 3
    claims = first["claims"]
    assert claims and claims[0]["calculation_id"] == calculation["calculation_id"]
    assert claims[0]["evidence_ids"]
    calls = len(api_workspace.provider.calls)
    assert client.get(f"{path}/results?page=2", headers=OWNER).status_code == 404
    assert len(api_workspace.provider.calls) == calls
    assert action(client, path, "continue", projected["revision"]).status_code == 409
    assert action(client, path, "next-page", projected["revision"]).status_code == 202
    second_state = wait_for(client, path, {"completed"})
    assert second_state["pages_available"] == 2
    second = client.get(f"{path}/results?page=2", headers=OWNER).json()
    assert second["result_offset"] == 1 and second["records"][0]["record_id"] != first["records"][0]["record_id"]
    assert len([call for call in api_workspace.provider.calls if call["schema_name"] == "research_extraction"]) == 3
    assert len(api_workspace.provider.calls) == calls  # This deterministic answer needs no model for display.
    assert client.get(f"{path}/results?page=1", headers=OWNER).json() == first


def test_running_cancel_polls_responsively_and_never_dispatches_again(api_workspace):
    entered, release = Event(), Event()
    respond = api_workspace.provider.respond

    def stalled(model, **kwargs):
        if kwargs["schema_name"] == "research_extraction":
            entered.set()
            assert release.wait(5)
        return respond(model, **kwargs)

    api_workspace.provider.respond = stalled
    client = api_workspace.client
    _, path = submit(client, document_ids=[1])
    try:
        assert entered.wait(3)
        started = time.perf_counter()
        running = client.get(path, headers=OWNER).json()
        assert time.perf_counter() - started < 1
        assert running["state"] == "running"
        events = client.get(f"{path}/events", headers=OWNER).json()
        assert any(event["kind"] == "scope_resolved" for event in events["events"])
        assert action(client, path, "cancel", running["revision"]).json()["state"] == "cancelling"
        assert wait_for(client, path, {"cancelling"})["state"] == "cancelling"
    finally:
        release.set()
    cancelled = wait_for(client, path)
    assert cancelled["state"] == "cancelled" and cancelled["continuation"] is None
    assert action(client, path, "cancel", running["revision"]).status_code == 202
    assert client.get(f"{path}/results", headers=OWNER).status_code == 404
    assert [call["schema_name"] for call in api_workspace.provider.calls] == ["query_understanding", "research_extraction"]


@pytest.mark.parametrize(("failure", "expected", "state"), [
    (llm_client.LLMTimeoutError("private provider info"), "provider_timeout", "failed"),
    (SQLAlchemyError("private database info"), "storage", "failed"),
])
def test_technical_failures_are_controlled(api_workspace, monkeypatch, failure, expected, state):
    def fail(*args, **kwargs):
        raise failure

    if isinstance(failure, SQLAlchemyError):
        monkeypatch.setattr(research_runs, "_worker_principal", fail)
    else:
        api_workspace.provider.respond = fail
    _, path = submit(api_workspace.client)
    finished = wait_for(api_workspace.client, path)
    assert finished["state"] == state and finished["error"]["code"] == expected
    assert finished["answer_status"] is None
    assert "private" not in json.dumps(finished)


def test_provider_admission_schedules_research_and_resumes_without_redoing_planning(api_workspace):
    previous = api_workspace.provider.respond
    attempted = False

    def defer(model, **kwargs):
        nonlocal attempted
        if kwargs["schema_name"] == "research_extraction" and not attempted:
            attempted = True
            tally = llm_client._request_tally.get()
            tally.count -= 1  # The mock fixture increments on entry.
            tally.deferred += 1
            raise llm_client.LLMAdmissionDeferred("synthetic capacity", retry_after=2)
        return previous(model, **kwargs)

    api_workspace.provider.respond = defer
    _, path = submit(api_workspace.client, document_ids=[1])
    completed = wait_for(
        api_workspace.client, path, states={"completed", "failed", "cancelled", "interrupted"},
    )
    assert completed["state"] == "completed" and completed["answer_status"] == "complete"
    page = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    assert page["research_statistics"]["provider_calls"] == 1 and page["answer_provider_calls"] == 0
    assert sum(call["schema_name"] == "query_understanding" for call in api_workspace.provider.calls) == 1


def test_repeated_capacity_deferrals_schedule_one_continuation_each_time(api_workspace):
    previous = api_workspace.provider.respond
    deferred = 0

    def defer_twice(model, **kwargs):
        nonlocal deferred
        if kwargs["schema_name"] == "research_extraction" and deferred < 2:
            deferred += 1
            tally = llm_client._request_tally.get()
            tally.deferred += 1
            tally.retry_at = max(tally.retry_at, time.monotonic() + 1)
            raise llm_client.LLMAdmissionDeferred("synthetic capacity", retry_after=1)
        return previous(model, **kwargs)

    api_workspace.provider.respond = defer_twice
    _, path = submit(api_workspace.client, document_ids=[1])
    completed = wait_for(
        api_workspace.client, path, states={"completed", "failed", "cancelled", "interrupted"},
    )
    assert completed["state"] == "completed"
    assert deferred == 2
    schemas = [call["schema_name"] for call in api_workspace.provider.calls]
    assert schemas.count("query_understanding") == 1
    assert schemas.count("research_extraction") == 3


def test_provider_rate_limit_uses_retry_delay_for_automatic_resume(api_workspace):
    previous = api_workspace.provider.respond
    limited = False

    def limit_once(model, **kwargs):
        nonlocal limited
        if kwargs["schema_name"] == "research_extraction" and not limited:
            limited = True
            raise llm_client.LLMRateLimitError("synthetic rate limit", retry_after=1)
        return previous(model, **kwargs)

    api_workspace.provider.respond = limit_once
    _, path = submit(api_workspace.client, document_ids=[1])
    completed = wait_for(
        api_workspace.client, path, states={"completed", "failed", "cancelled", "interrupted"},
    )
    assert completed["state"] == "completed"
    schemas = [call["schema_name"] for call in api_workspace.provider.calls]
    assert schemas.count("query_understanding") == 1
    assert schemas.count("research_extraction") == 2


def test_cancel_while_waiting_prevents_scheduled_provider_resume(api_workspace):
    previous = api_workspace.provider.respond
    deferred = False

    def defer_once(model, **kwargs):
        nonlocal deferred
        if kwargs["schema_name"] == "research_extraction" and not deferred:
            deferred = True
            raise llm_client.LLMAdmissionDeferred("synthetic capacity", retry_after=2)
        return previous(model, **kwargs)

    api_workspace.provider.respond = defer_once
    _, path = submit(api_workspace.client, document_ids=[1])
    waiting = wait_for(api_workspace.client, path)
    assert waiting["state"] == "awaiting_continuation"
    premature = action(api_workspace.client, path, "continue", waiting["revision"])
    assert premature.status_code == 409
    assert premature.headers.get("Retry-After") is not None
    cancelled = action(api_workspace.client, path, "cancel", waiting["revision"])
    assert cancelled.status_code == 202 and cancelled.json()["state"] == "cancelled"
    time.sleep(2.1)
    schemas = [call["schema_name"] for call in api_workspace.provider.calls]
    assert schemas.count("query_understanding") == 1
    assert schemas.count("research_extraction") == 1


def test_planning_deferral_retries_same_run(api_workspace):
    previous = api_workspace.provider.respond
    attempted = False

    def defer(model, **kwargs):
        nonlocal attempted
        if kwargs["schema_name"] == "query_understanding" and not attempted:
            attempted = True
            raise llm_client.LLMAdmissionDeferred("synthetic capacity", retry_after=1)
        return previous(model, **kwargs)

    api_workspace.provider.respond = defer
    _, path = submit(api_workspace.client, document_ids=[1])
    completed = wait_for(
        api_workspace.client, path, states={"completed", "failed", "cancelled", "interrupted"},
    )
    assert completed["state"] == "completed" and completed["answer_status"] == "complete"
    assert sum(call["schema_name"] == "query_understanding" for call in api_workspace.provider.calls) == 2


def test_answer_association_deferral_reuses_completed_extraction(api_workspace):
    api_workspace.intent = _fact(name="Start date", kind="date", unit=None)
    api_workspace.library.data[(1, 12)] = (["Job J-5 | End date: 2026-12-08."], "Schedule.txt")
    previous = api_workspace.provider.respond
    attempts = 0

    def defer(model, **kwargs):
        nonlocal attempts
        if kwargs["schema_name"] == "answer_associations":
            attempts += 1
            if attempts == 1:
                raise llm_client.LLMAdmissionDeferred("synthetic capacity", retry_after=1)
            return model.model_validate({"items": (
                {"reference": "F1", "verdict": "unsupported", "shared_literal": None},
            )})
        return previous(model, **kwargs)

    api_workspace.provider.respond = defer
    _, path = submit(api_workspace.client, document_ids=[1], question="When did job J-5 start?")
    completed = wait_for(
        api_workspace.client, path, states={"completed", "failed", "cancelled", "interrupted"},
    )
    assert completed["state"] == "completed"
    assert attempts == 2
    assert sum(call["schema_name"] == "research_extraction" for call in api_workspace.provider.calls) == 1


def test_classification_document_rows_survive_public_projection(api_workspace):
    from document_agent.processing.document_profile import Classification

    api_workspace.library.data = {
        (1, 12): (["Synthetic policy."], "Current policy.txt"),
        (3, 33): (["Unclassified text."], "Unclassified.txt"),
    }
    api_workspace.library.profiles[(1, 12)] = SimpleNamespace(
        freshness="current", status="completed", profile=SimpleNamespace(
            document_id=1, version_id=12, coverage=SimpleNamespace(status="complete"),
            classification=Classification(status="identified", category="Governance", document_type="Policy"),
            classification_candidates=(),
        ),
    )
    api_workspace.intent = understanding(
        primary_intent="document_discovery", secondary_intents=["listing"], requested_fields=[],
        document_type_hints=["Policy"], aggregations=[], record_subject=None, record_grain="unspecified",
        completeness="exhaustive", output={"format": "list", "requested_limit": None},
    )
    _, path = submit(api_workspace.client, question="List all policies.")
    assert wait_for(api_workspace.client, path)["answer_status"] == "partial"
    body = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    assert [item["name"] for item in body["documents"]] == ["Current policy.txt", "Unclassified.txt"]
    assert [item["inclusion"] for item in body["documents"]] == ["included", "unknown"]
    assert body["documents"][0]["classifications"][0]["document_type"] == "Policy"
    assert body["documents"][1]["classifications"][0]["status"] == "unknown"
    assert body["answer_text"] and "unresolved_classifications" in body["limitations"]
    assert body["research_statistics"]["provider_calls"] == body["answer_provider_calls"] == 0


def test_plain_catalogue_listing_and_count_require_no_provider_calls(api_workspace):
    api_workspace.library.data.pop((1, 11))
    client = api_workspace.client
    _, listed = submit(client, question="List all the documents in my library.")
    _, counted = submit(client, question="How many documents are in my library?")
    assert wait_for(client, listed)["answer_status"] == "complete"
    assert wait_for(client, counted)["answer_status"] == "complete"
    listing = client.get(f"{listed}/results", headers=OWNER).json()
    assert [item["name"] for item in listing["documents"]] == ["Current register.txt"]
    count = client.get(f"{counted}/results", headers=OWNER).json()
    assert count["calculations"][0]["result"]["value"]["value"] == "1"
    assert listing["answer_text"] and count["answer_text"]
    assert api_workspace.provider.calls == []


def test_clarification_insufficiency_and_expiry(api_workspace):
    client = api_workspace.client
    api_workspace.intent = _fact().model_copy(update={"ambiguities": ("Which register should I use?",)})
    _, clarification = submit(client)
    state = wait_for(client, clarification)
    result = client.get(f"{clarification}/results", headers=OWNER).json()
    assert state["answer_status"] == "clarification_required"
    assert result["clarifications"]
    api_workspace.intent = _fact()
    api_workspace.library.data.clear()
    _, empty = submit(client)
    assert wait_for(client, empty)["answer_status"] == "insufficient_evidence"
    with api_workspace.coordinator._lock:
        for run in api_workspace.coordinator._runs.values():
            run.expires = 0
    api_workspace.coordinator.prune()
    gone = client.get(empty, headers=OWNER)
    assert gone.status_code == 410 and gone.json()["detail"]["code"] == "run_expired"
    assert client.get(empty, headers=OTHER).status_code == 404
    assert api_workspace.coordinator._size == 0


def test_unsupported_topology_is_controlled_and_other_routes_remain_registered(monkeypatch, tmp_path):
    monkeypatch.setattr(research_runs.tempfile, "gettempdir", lambda: str(tmp_path))
    first, second = ResearchCoordinator(), ResearchCoordinator()
    try:
        with pytest.raises(RunError, match="not found"):
            first.status(uuid4(), 7)
        with pytest.raises(RunError) as rejected:
            second.status(uuid4(), 7)
        assert rejected.value.status == 503
        assert rejected.value.code == "single_process_required"
        paths = app.openapi()["paths"]
        assert all("post" in paths[path] for path in ("/documents/search", "/documents/ask"))
    finally:
        first.close()
        second.close()


def test_revoked_session_interrupts_queued_or_resumed_work(api_workspace):
    del api_workspace.owner_sessions[7]
    _, path = submit(api_workspace.client)
    interrupted = wait_for(api_workspace.client, path)
    assert interrupted["state"] == "interrupted" and interrupted["error"]["code"] == "unauthorized"
    assert not api_workspace.provider.calls


def test_pool_queue_and_activity_retention_are_bounded(monkeypatch):
    from document_agent.api.research_contracts import ResearchSubmission
    from document_agent.processing.research_activity import report_research_activity

    entered, release = Event(), Event()
    lock = Lock()
    owners = []
    counters = {"active": 0, "peak": 0}

    def blocked(_, *, principal):
        with lock:
            owners.append(principal.user.id)
            counters["active"] += 1
            counters["peak"] = max(counters["peak"], counters["active"])
            if counters["active"] == MAX_ACTIVE:
                entered.set()
        for i in range(MAX_EVENTS + 10):
            report_research_activity("source_examined", count=i)
        try:
            assert release.wait(5)
            return research_runs.ResearchAnswer(None, None, research_runs_answer())
        finally:
            with lock:
                counters["active"] -= 1

    def research_runs_answer():
        from document_agent.processing.answer_result import AnswerResult
        return AnswerResult(
            research_id=None, plan_fingerprint=None, status="unavailable", execution="failed",
            error=research_runs.AnswerError(code="provider_unavailable"),
        )

    monkeypatch.setattr(research_runs, "answer_question", blocked)
    monkeypatch.setattr(research_runs, "_worker_principal", lambda owner, sid: AuthenticatedPrincipal(
        UserModel(id=owner), UserSessionModel(id=sid),
    ))
    coordinator = ResearchCoordinator(enforce_single_process=False)
    request = ResearchSubmission(question="What is documented?")
    try:
        runs = {owner: coordinator.submit(owner, owner, request, None) for owner in range(1, MAX_ACTIVE + MAX_QUEUED + 1)}
        assert entered.wait(3)
        with pytest.raises(RunError) as full:
            coordinator.submit(999, 999, request, None)
        assert full.value.status == 429
        with pytest.raises(RunError, match="already have"):
            coordinator.submit(1, 1, request, None)
        live = coordinator.events(runs[1].run_id, 1, 0, MAX_EVENTS)
        assert live.history_truncated and len(live.events) == MAX_EVENTS
        queued = runs[MAX_ACTIVE + 1]
        assert coordinator.status(queued.run_id, MAX_ACTIVE + 1).state == "queued"
        assert coordinator.command(queued.run_id, MAX_ACTIVE + 1, MAX_ACTIVE + 1,
                                   "cancel", queued.revision).state == "cancelled"
        release.set()
    finally:
        release.set()
        coordinator.close()
    assert counters["peak"] == MAX_ACTIVE
    assert MAX_ACTIVE + 1 not in owners


@pytest.mark.parametrize("documents", [3, 25, 100, 400, 401, 1_000, 1_001])
def test_synthetic_document_scale(api_workspace, documents):
    api_workspace.intent = understanding(
        primary_intent="counting", secondary_intents=["document_discovery"], requested_fields=[],
        aggregations=[{"function": "count", "field": None, "result_name": "document count"}],
        record_subject="document",
    )
    library = api_workspace.library
    library.data = {(document, document + 100): ([None], f"Document {document}")
                    for document in range(1, documents + 1)}
    library.owners = {documents + 1: 8}
    library.data[(documents + 1, documents + 101)] = (["PRIVATE"], "Other account")
    client = api_workspace.client
    start = time.perf_counter()
    _, path = submit(client, question="How many documents are there?")
    submitted = time.perf_counter()
    pauses = 0
    while (terminal := wait_for(client, path))["state"] == "awaiting_continuation":
        pauses += 1
        assert pauses <= 60
        response = action(client, path, "continue", terminal["revision"])
        assert response.status_code == 202, response.text
    done = time.perf_counter()
    assert terminal["state"] == "completed"
    first_started = time.perf_counter()
    result = client.get(f"{path}/results", headers=OWNER)
    assert result.status_code == 200, result.text
    result_time = time.perf_counter() - first_started
    data = result.json()
    covered = data["coverage"]["research"]
    assert covered["documents_evaluated"] == min(1_000, documents)
    assert covered["documents_remaining"] == max(0, documents - 1_000)
    assert covered["enumeration"] == ("partial" if documents > 1_000 else "complete")
    calculation, = data["calculations"]
    assert calculation["result"]["value"]["value"] == str(min(1_000, documents))
    assert calculation["qualifier"] == ("incomplete" if documents > 1_000 else "final")
    assert all(limit <= 20 for _, limit in library.manifest_calls)
    assert not library.page_calls
    assert len(api_workspace.provider.calls) == 1
    assert "Other account" not in result.text
    print(f"scale docs={documents} submit_ms={(submitted-start)*1000:.1f} "
          f"completed_ms={(done-start)*1000:.1f} result_ms={result_time*1000:.1f} "
          f"research_pauses={pauses} result_bytes={len(result.content)} "
          f"retained_bytes={api_workspace.coordinator._size} provider_calls={len(api_workspace.provider.calls)}")


def test_synthetic_row_scale_and_exact_aggregate_across_result_pages(api_workspace):
    api_workspace.intent = understanding()
    api_workspace.library.owners.clear()
    api_workspace.library.data = {
        (doc, doc + 100): (["\n".join(f"Asset {index} | Amount: USD 0.01." for index in range(10))], f"Register {doc}")
        for doc in range(1, 27)
    }
    client = api_workspace.client
    start = time.perf_counter()
    _, path = submit(client)
    while (terminal := wait_for(client, path))["state"] == "awaiting_continuation":
        assert action(client, path, "continue", terminal["revision"]).status_code == 202
    assert terminal["state"] == "completed"
    first = client.get(f"{path}/results", headers=OWNER)
    assert first.status_code == 200, first.text
    body = first.json()
    assert len(body["records"]) == 250
    assert body["calculations"][0]["result"]["value"]["value"] == "2.60"
    assert body["calculations"][0]["qualifier"] == "known_subtotal"
    before_next = time.perf_counter()
    assert action(client, path, "next-page", terminal["revision"]).status_code == 202
    assert wait_for(client, path)["pages_available"] == 2
    second = client.get(f"{path}/results?page=2", headers=OWNER).json()
    assert second["result_offset"] == 250 and len(second["records"]) == 10
    ids = {row["record_id"] for row in body["records"] + second["records"]}
    assert len(ids) == 260
    extraction_calls = sum(call["schema_name"] == "research_extraction" for call in api_workspace.provider.calls)
    assert extraction_calls == 26
    print(f"scale rows=260 first_page_bytes={len(first.content)} "
          f"research_ms={(before_next-start)*1000:.1f} next_page_ms={(time.perf_counter()-before_next)*1000:.1f} "
          f"extraction_calls={extraction_calls}")


def test_large_page_count_respects_batch_budget_and_does_not_duplicate_records(api_workspace):
    api_workspace.library.data = {(1, 11): ([""] * 179 + ["Asset A | Amount: USD 0.01."], "Long source")}
    _, path = submit(api_workspace.client, document_ids=[1])
    state = wait_for(api_workspace.client, path)
    assert state["state"] == "completed"
    page = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    assert len(page["records"]) == 1
    assert page["coverage"]["research"]["blank_pages"] == 179
    assert page["citations"][0]["page_number"] == 180
    events = api_workspace.client.get(f"{path}/events", headers=OWNER).json()["events"]
    assert any(event["kind"] == "budget_reached" for event in events)
    assert sum(call["schema_name"] == "research_extraction" for call in api_workspace.provider.calls) == 1


def test_exact_page_query_binds_owner_document_version_and_unicode_offsets(monkeypatch):
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import Session

    engine = create_engine("sqlite://")

    @event.listens_for(engine, "connect")
    def register_settings(connection, _):
        connection.create_function("set_config", 3, lambda key, value, local: value)

    @contextmanager
    def local_session():
        with Session(engine) as session:
            yield session

    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE documents (id int, name text, owner_id int)"
        )
        connection.exec_driver_sql(
            "CREATE TABLE versions (id int, document_id int, version_number int)"
        )
        connection.exec_driver_sql(
            "CREATE TABLE extracted_pages (version_id int, page_number int, extracted_text text, status text)"
        )
        connection.exec_driver_sql("INSERT INTO documents VALUES (1, 'One', 7), (2, 'Two', 8)")
        connection.exec_driver_sql("INSERT INTO versions VALUES (11, 1, 1), (12, 1, 2), (22, 2, 1)")
        connection.exec_driver_sql(
            "INSERT INTO extracted_pages VALUES "
            "(11, 1, 'A🚀B', 'ocr_extracted'), (12, 1, 'new', 'extracted'), (22, 1, 'other', 'extracted')"
        )
        monkeypatch.setattr(research_routes, "session_scope", local_session)
    try:
        old = research_routes.exact_page(7, 1, 11, 1, 2)
        assert old.text == "B" and old.offset == 2 and old.total_characters == 3
        assert old.status == "ocr_extracted" and old.version_number == 1
        assert research_routes.exact_page(7, 1, 12, 1, 0).text == "new"
        for owner, document, version, page in ((8, 1, 11, 1), (7, 1, 22, 1), (7, 1, 11, 2)):
            with pytest.raises(RunError) as denied:
                research_routes.exact_page(owner, document, version, page, 0)
            assert denied.value.status == 404
    finally:
        engine.dispose()


def test_targeted_search_uses_ranked_canonical_evidence(api_workspace):
    api_workspace.library.keyword = {"amount": ((1, 12, 1),)}
    _, path = submit(api_workspace.client)
    state = wait_for(api_workspace.client, path)
    assert state["state"] == "completed"
    body = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    assert body["records"][0]["version_id"] == 12
    assert body["coverage"]["research"]["total_documents"] is None
    assert "OTHER OWNER DATA" not in json.dumps(body)
    assert api_workspace.library.discover_calls == 1
    assert api_workspace.library.search_calls


def test_combined_narrative_claim_uses_reviewed_source(api_workspace):
    api_workspace.library.data[(1, 12)] = (
        ["The release protocol requires an independent reviewer."], "Release protocol",
    )
    api_workspace.intent = understanding(
        primary_intent="summarization", requested_fields=[], aggregations=[], record_subject=None,
        document_references=["Release protocol"], completeness="targeted",
        output={"format": "summary", "requested_limit": None},
    )
    initial = api_workspace.provider.respond

    def provider_response(model, **kwargs):
        if kwargs["schema_name"] == "research_answer_claims":
            return model.model_validate_json(json.dumps({"claims": [{
                "text": "The release protocol requires an independent reviewer.",
                "evidence_ids": [kwargs["data"]["evidence"][0]["reference"]],
                "kind": "source_statement", "uncertain": False,
            }]}))
        if kwargs["schema_name"] == "research_answer_claim_review":
            return model.model_validate_json(json.dumps({"items": [{"reference": "C1", "verdict": "supported"}]}))
        return initial(model, **kwargs)

    api_workspace.provider.respond = provider_response
    _, path = submit(api_workspace.client, question="Summarize the Release protocol.")
    state = wait_for(api_workspace.client, path)
    assert state["state"] == "completed" and state["answer_status"] in {"complete", "partial"}
    body = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    claim, = body["claims"]
    citation, = body["citations"]
    assert body["answer_text"] == claim["text"] == citation["quote"]
    assert claim["evidence_ids"] == [citation["evidence_id"]] and citation["version_id"] == 12
    assert api_workspace.library.discover_calls == 0 and not api_workspace.library.search_calls
    assert [call["schema_name"] for call in api_workspace.provider.calls] == [
        "query_understanding", "research_answer_claims", "research_answer_claim_review",
    ]


def test_api_reuses_current_structured_profile_and_checks_the_quote(api_workspace):
    from document_agent.processing.document_profile import (
        Classification, DocumentIntelligenceProfile, KeyFact, PageCoverage, ProcessingCoverage, SourceEvidence,
    )

    text = "Asset A | Amount: USD 1.00."
    span = SourceEvidence(document_id=1, version_id=12, page_number=1, start_offset=0,
                          end_offset=len(text), quote=text)
    profile = DocumentIntelligenceProfile(
        document_id=1, version_id=12, source_fingerprint="a" * 64,
        coverage=ProcessingCoverage(
            status="complete", total_pages=1, budget_limited=(), failures=(),
            page_ranges=(PageCoverage(start_page=1, end_page=1, status="examined"),),
        ), classification=Classification(status="unknown", category=None, document_type=None),
        classification_candidates=(), title=None, purpose=None, context=None, summary=None,
        languages=(), topics=(), entities=(), available_information=(), sections=(),
        key_facts=(KeyFact(label="amount", value="USD 1.00", evidence=span),),
        supporting_evidence=(span,),
    )
    api_workspace.library.profiles[(1, 12)] = SimpleNamespace(
        freshness="current", status="completed", requires_extraction=False, profile=profile,
    )
    _, path = submit(api_workspace.client, document_ids=[1])
    assert wait_for(api_workspace.client, path)["answer_status"] == "complete"
    answer = api_workspace.client.get(f"{path}/results", headers=OWNER).json()
    assert answer["records"][0]["cells"][0]["candidates"][0]["normalized"]["value"] == "1.00"
    assert answer["citations"][0]["quote"] == text
    assert [call["schema_name"] for call in api_workspace.provider.calls] == ["query_understanding"]


def test_cancel_retains_validated_preview_and_releases_opaque_token(api_workspace, monkeypatch):
    from document_agent.processing import research

    monkeypatch.setattr(research_plan, "ResearchBudget", lambda: ResearchBudget(documents_per_batch=1))
    api_workspace.intent = understanding()
    api_workspace.library.data = {
        (d, 10 + d): ([f"Asset A | Amount: USD 0.{d}0."], f"Register {d}") for d in range(1, 4)
    }
    api_workspace.library.owners.clear()
    _, path = submit(api_workspace.client)
    paused = wait_for(api_workspace.client, path)
    assert paused["preview_available"] and paused["continuation"] == "research" and len(research._RUNS) == 1
    previous = api_workspace.client.get(f"{path}/results?page=0", headers=OWNER).json()
    cancelled = action(api_workspace.client, path, "cancel", paused["revision"]).json()
    assert cancelled["state"] == "cancelled" and cancelled["preview_available"]
    assert not research._RUNS
    assert api_workspace.client.get(f"{path}/results?page=0", headers=OWNER).json() == previous
    assert action(api_workspace.client, path, "continue", cancelled["revision"]).status_code == 409


def test_retained_payload_capacity_is_a_controlled_interruption(api_workspace, monkeypatch):
    monkeypatch.setattr(research_runs, "MAX_RUN_BYTES", 64)
    _, path = submit(api_workspace.client, document_ids=[1])
    state = wait_for(api_workspace.client, path)
    assert state["state"] == "interrupted" and state["error"]["code"] == "answer_budget"
    assert state["answer_status"] is None and api_workspace.client.get(f"{path}/results", headers=OWNER).status_code == 404
    assert api_workspace.coordinator._size == 0
