"""Offline verification of Phase 3 projection, ownership predicates and orchestration."""

import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from tests.provider_errors import APIStatusError
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql

from document_agent.db import intelligence_repository as repository
from document_agent.db.postgres_catalogue import OwnedVersionPages, PersistedPage
from document_agent.processing import intelligence_worker, llm_client, worker
from document_agent.processing.contextual_index import build_contextual_index
from document_agent.processing.document_profile import (
    BatchFailure,
    Classification,
    DocumentIntelligenceProfile,
    DocumentProfileRequest,
    Entity,
    KeyFact,
    LogicalSection,
    PageCoverage,
    ProcessingCoverage,
    SourceEvidence,
)
from document_agent.processing.document_understanding import source_content_fingerprint
from document_agent.processing.retrieval import ContextualSearch, search_contextual_documents


REQUEST = DocumentProfileRequest(owner_id=7, document_id=12, version_id=17)
CLAIM = repository.IntelligenceClaim(REQUEST, "synthetic-token", 1, 2.5)
LEASE = timedelta(seconds=30)
TEXT = "Stock reference AX-7/04. Synthetic source evidence."


def test_intelligence_retry_limit_defaults_to_five(monkeypatch):
    monkeypatch.delenv(intelligence_worker.MAX_ATTEMPTS_VARIABLE, raising=False)

    assert intelligence_worker.configured_intelligence_attempts() == 5


def _profile() -> DocumentIntelligenceProfile:
    quote = "Stock reference AX-7/04."
    evidence = SourceEvidence(
        document_id=12, version_id=17, page_number=1, start_offset=0,
        end_offset=len(quote), quote=quote,
    )
    fingerprint = source_content_fingerprint(
        OwnedVersionPages(1, iter((PersistedPage(1, "extracted", TEXT),)))
    )
    return DocumentIntelligenceProfile(
        document_id=12, version_id=17, source_fingerprint=fingerprint,
        coverage=ProcessingCoverage(
            status="complete", total_pages=1, budget_limited=(), failures=(),
            page_ranges=(PageCoverage(start_page=1, end_page=1, status="examined"),),
        ),
        classification=Classification(
            status="identified", category="Manufacturing", document_type="Stock inventory",
        ),
        classification_candidates=(),
        title="Plant inventory", purpose="Report stock", context="Receiving operations",
        summary="Lists parts and suppliers. password=very-private",
        languages=("English",), topics=("Stock", "Stock"),
        entities=(Entity(name="Acme", kind="Supplier"),),
        available_information=("Part references",),
        sections=(LogicalSection(start_page=1, end_page=1, title="Incoming materials"),),
        key_facts=(
            KeyFact(label="Part reference", value="AX-7/04", evidence=evidence),
            KeyFact(label="Access token", value="AX-7/04", evidence=evidence),
        ),
        supporting_evidence=(evidence,),
    )


def test_contextual_index_is_deterministic_weighted_and_preserves_exact_values() -> None:
    profile = _profile()
    index = build_contextual_index(profile)
    assert index == build_contextual_index(profile)
    a, b, c, d = index.weighted_text
    assert a == "Plant inventory\nManufacturing\nStock inventory\nPart references"
    assert b == "Acme\nStock\nIncoming materials"
    assert c == "Report stock\nReceiving operations\nLists parts and suppliers.\nEnglish"
    assert d == "Part reference AX-7/04"
    assert index.metadata == {
        "categories": ["manufacturing"], "types": ["stock inventory"], "entities": ["acme"],
        "topics": ["stock"], "available_information": ["part references"],
        "exact_values": ["ax-7/04"],
    }
    serialized = repr(index)
    assert "very-private" not in serialized
    assert "Synthetic source evidence" not in serialized
    assert "Access token" not in serialized
    compiled = str(index.vector().compile(dialect=postgresql.dialect()))
    assert compiled.count("setweight(to_tsvector('pg_catalog.simple'::regconfig") == 4


def test_contextual_search_binds_scope_weighted_rank_and_exact_filters() -> None:
    session = Mock()
    session.execute.return_value.mappings.return_value.all.return_value = []
    criteria = ContextualSearch(
        query="materials", entity="ACME", topic="Stock", category="Manufacturing",
        document_type="Stock inventory", available_information="Part references",
        exact_value="AX-7/04", document_ids=(12,), version_ids=(17,), limit=3, offset=2,
    )
    assert search_contextual_documents(criteria, owner_id=7, session=session) == []
    query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(query)
    assert "documents.owner_id =" in sql
    assert "document_intelligence.owner_id = documents.owner_id" in sql
    assert "document_intelligence.search_vector @@ websearch_to_tsquery" in sql
    assert "document_intelligence.search_metadata @>" in sql
    assert "document_intelligence.schema_revision =" in sql
    assert "ORDER BY ts_rank" in sql and "DESC, documents.id, versions.id" in sql
    assert "EXISTS" not in sql
    assert query.params["owner_id_1"] == 7
    assert query.params["search_metadata_1"]["exact_values"] == ["ax-7/04"]

    search_contextual_documents(ContextualSearch(), owner_id=7, session=session)
    assert "versions_1.version_number > versions.version_number" in str(
        session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    )
    with pytest.raises(ValueError):
        search_contextual_documents(criteria, owner_id=None, session=session)
    with pytest.raises(ValidationError):
        ContextualSearch(limit=101)


def _mock_session(monkeypatch) -> Mock:
    session = Mock()

    @contextmanager
    def session_scope():
        yield session

    monkeypatch.setattr(repository, "session_scope", session_scope)
    return session


@pytest.mark.parametrize(
    ("source_text", "rowcount", "expected"),
    [(TEXT, 1, "published"), (TEXT, 0, "claim_lost"), (TEXT + " Changed.", 1, "source_changed")],
)
def test_publication_rechecks_source_and_claim(monkeypatch, source_text, rowcount, expected) -> None:
    session = _mock_session(monkeypatch)
    session.scalar.side_effect = [REQUEST.document_id, REQUEST.version_id, REQUEST.version_id]
    session.execute.return_value.rowcount = rowcount

    @contextmanager
    def source(document_id, *, version_id, owner_id, session):
        assert (document_id, version_id, owner_id) == (12, 17, 7)
        yield OwnedVersionPages(1, iter((PersistedPage(1, "extracted", source_text),)))

    monkeypatch.setattr(repository, "open_owned_version_pages", source)
    assert repository.publish_intelligence(CLAIM, _profile()) == expected
    if expected == "source_changed":
        session.execute.assert_not_called()
        session.commit.assert_not_called()
    else:
        query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
        assert "claim_token =" in str(query)
        assert "lease_expires_at > clock_timestamp()" in str(query)
        assert query.params["source_fingerprint"] == _profile().source_fingerprint
        assert query.params["profile"] == _profile().model_dump(mode="json")
        assert query.params["search_metadata"]["exact_values"] == ["ax-7/04"]
        session.commit.assert_called_once()


def test_backfill_dry_run_is_bounded_read_only_and_reports_availability(monkeypatch) -> None:
    session = _mock_session(monkeypatch)

    def row(id, status=None, *, current=False, has_pages=True, readable=True):
        profile = _profile().model_copy(update={"version_id": id, "key_facts": (), "supporting_evidence": ()})
        return SimpleNamespace(
            id=id, document_id=12, owner_id=7, job_owner=7, status=status,
            current=current, has_pages=has_pages, readable=readable,
            profile=profile.model_dump(mode="json"), source_fingerprint=profile.source_fingerprint,
            coverage_status=profile.coverage.status,
        )

    session.execute.return_value.all.return_value = [
        row(4), row(5, "completed", current=True), row(6, "processing"),
        row(7, "failed"), row(8, has_pages=False, readable=False), row(9, readable=False),
    ]
    report = repository.schedule_intelligence_backfill(owner_id=7, limit=6, after_version_id=3)
    assert (report.examined, report.eligible, report.scheduled, report.next_after_version_id) == (6, 1, 0, 9)
    assert (report.already_current, report.already_queued, report.skipped) == (1, 1, 2)
    assert (report.requires_extraction, report.no_usable_content) == (1, 1)
    session.execute.assert_called_once()
    query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "documents.owner_id =" in str(query) and "ORDER BY versions.id" in str(query)
    assert "LIMIT" in str(query) and "FOR UPDATE" not in str(query)
    session.commit.assert_not_called()


def test_extraction_schedule_rolls_back_if_final_lease_check_fails(monkeypatch) -> None:
    session = Mock()

    @contextmanager
    def scope():
        yield session

    steps = []
    monkeypatch.setattr(worker, "session_scope", scope)
    monkeypatch.setattr(worker, "persist_page_results", lambda *args: steps.append("pages") or True)
    monkeypatch.setattr(worker, "schedule_extracted_version", lambda *args: steps.append("schedule"))
    session.execute.side_effect = lambda statement: steps.append("lease_check") or SimpleNamespace(rowcount=0)
    claim = worker.ClaimedJob(1, 17, 12, 7, "synthetic.txt", "claim-token", 1)
    assert not worker.complete_job(claim, [])
    assert steps == ["pages", "schedule", "lease_check"]
    session.rollback.assert_called_once()
    session.commit.assert_not_called()


@pytest.mark.parametrize(
    ("reason", "retry"),
    [("timeout", True), ("rate_limit", True), ("provider", True), ("invalid_response", True),
     ("invalid_evidence", True), ("configuration", False), ("provider_rejected", False),
     ("input_limit", False), ("output_limit", False)],
)
def test_intelligence_failure_preserves_extraction_and_classifies_retries(monkeypatch, reason, retry) -> None:
    coverage = ProcessingCoverage(
        status="failed", total_pages=1, budget_limited=(),
        page_ranges=(PageCoverage(start_page=1, end_page=1, status="unprocessed"),),
        failures=(BatchFailure(batch_number=1, pages=(1,), reason=reason),),
    )
    monkeypatch.setattr(
        intelligence_worker, "understand_document", lambda request, **kwargs: SimpleNamespace(coverage=coverage),
    )
    publish = Mock()
    fail = Mock(return_value=True)
    monkeypatch.setattr(intelligence_worker, "publish_intelligence", publish)
    monkeypatch.setattr(intelligence_worker, "fail_intelligence_job", fail)
    assert not intelligence_worker.process_intelligence_job(CLAIM, lease_duration=LEASE, max_attempts=3)
    publish.assert_not_called()
    fail.assert_called_once_with(CLAIM, reason=reason, retryable=retry, max_attempts=3)


def test_worker_requires_explicit_backfill_apply(monkeypatch, capsys) -> None:
    backfill = Mock(return_value=repository.BackfillReport())
    monkeypatch.setattr(worker, "schedule_intelligence_backfill", backfill)
    worker.main(["--mode", "backfill", "--owner-id", "7", "--after-version-id", "12", "--limit", "2"])
    assert backfill.call_args.kwargs == {
        "owner_id": 7, "after_version_id": 12, "limit": 2, "dry_run": True, "retry_failed": False,
    }
    assert json.loads(capsys.readouterr().out)["dry_run"] is True
    worker.main(["--mode", "backfill", "--apply", "--retry-failed"])
    assert backfill.call_args.kwargs["dry_run"] is False
    assert backfill.call_args.kwargs["retry_failed"] is True


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, llm_client.LLMAuthenticationError), (503, llm_client.LLMProviderError)],
)
def test_provider_boundaries_distinguish_permanent_errors_and_count_dispatches(
    monkeypatch, status, expected,
) -> None:
    request = httpx.Request("POST", "https://api.gemini.com/")
    failure = APIStatusError(
        "synthetic provider failure", body=None, response=httpx.Response(status, request=request),
    )

    @contextmanager
    def client(**kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(side_effect=failure),
        )))

    monkeypatch.setattr(llm_client, "Gemini", client)
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    with llm_client.count_provider_requests() as tally, pytest.raises(expected) as error:
        llm_client.request_structured(
            system_prompt="A prompt", data={}, schema_name="synthetic",
            schema={}, max_completion_tokens=100,
        )
    assert type(error.value) is expected
    assert tally.count == 1


def test_migration_ddl_renders_without_connecting_to_postgres(monkeypatch) -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[1] / "alembic"))
    revisions = ScriptDirectory.from_config(config)
    revision = revisions.get_revision("0007_document_intelligence")
    assert revision.revision == "0007_document_intelligence"
    assert revision.down_revision == "0006_owner_document_numbers"
    head = revisions.get_revision(revisions.get_current_head())
    assert head.revision == "0011_research_continuations"
    assert head.down_revision == "0010_durable_research_runs"
    assert revisions.get_revision(head.down_revision).down_revision == "0009_verified_knowledge"
    output = StringIO()
    migration = MigrationContext.configure(
        dialect_name="postgresql", opts={"as_sql": True, "output_buffer": output},
    )
    monkeypatch.setattr(revision.module, "op", Operations(migration))
    revision.module.upgrade()
    sql = output.getvalue()
    assert "CREATE TABLE document_intelligence" in sql
    assert "FOREIGN KEY(version_id) REFERENCES versions (id) ON DELETE CASCADE" in sql
    assert "USING gin (search_vector)" in sql
    assert "USING gin (search_metadata jsonb_path_ops)" in sql
    assert "AFTER INSERT OR UPDATE OR DELETE ON extracted_pages" in sql
    assert "AFTER UPDATE OF owner_id ON documents" in sql
    output.truncate(0)
    output.seek(0)
    revision.module.downgrade()
    assert "DROP TABLE document_intelligence" in output.getvalue()
    assert "DROP TABLE extracted_pages" not in output.getvalue()

    output.truncate(0)
    output.seek(0)
    verified = revisions.get_revision("0009_verified_knowledge")
    monkeypatch.setattr(verified.module, "op", Operations(migration))
    verified.module.upgrade()
    assert "CREATE TABLE verified_knowledge" in output.getvalue()
    assert "FOREIGN KEY(version_id) REFERENCES versions (id) ON DELETE CASCADE" in output.getvalue()
    output.truncate(0)
    output.seek(0)
    monkeypatch.setattr(head.module, "op", Operations(migration))
    head.module.upgrade()
    assert "research_continuations" in output.getvalue()


def test_expired_lease_recovery_requeues_or_fails_at_the_attempt_limit(monkeypatch):
    session = _mock_session(monkeypatch)
    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    session.scalar.return_value = now
    session.scalars.return_value.all.return_value = jobs = [
        SimpleNamespace(status="processing", attempt_count=1, claim_token="first"),
        SimpleNamespace(status="processing", attempt_count=3, claim_token="last"),
    ]
    assert repository.recover_intelligence_jobs(max_attempts=3) == (1, 1)
    assert jobs[0].status == "pending" and jobs[0].next_attempt_at == now + timedelta(seconds=1)
    assert jobs[1].status == "failed" and jobs[1].completed_at == now
    assert all(job.claim_token is None and job.lease_expires_at is None for job in jobs)
    sql = str(session.scalars.call_args.args[0].compile(dialect=postgresql.dialect()))
    assert "lease_expires_at <=" in sql and "FOR UPDATE SKIP LOCKED" in sql
    session.commit.assert_called_once()


def test_publication_rejects_a_fragment_with_canonical_quote_and_fingerprint(monkeypatch):
    session = _mock_session(monkeypatch)
    session.scalar.side_effect = [REQUEST.document_id, REQUEST.version_id, REQUEST.version_id]

    @contextmanager
    def source(*args, **kwargs):
        yield OwnedVersionPages(1, iter((PersistedPage(1, "extracted", TEXT),)))

    monkeypatch.setattr(repository, "open_owned_version_pages", source)
    profile = _profile()
    fact = profile.key_facts[0].model_copy(update={"value": "7"})
    assert repository.publish_intelligence(CLAIM, profile.model_copy(update={"key_facts": (fact,)})) == "invalid_profile"
    session.execute.assert_not_called()
    session.commit.assert_not_called()


def test_multiline_summary_does_not_duplicate_weighted_purpose_or_context():
    profile = _profile().model_copy(update={"summary": "Report stock\nLists Acme parts."})
    assert build_contextual_index(profile).weighted_text[2] == (
        "Report stock\nReceiving operations\nLists Acme parts.\nEnglish"
    )


@pytest.mark.parametrize("status", [429, 503, 401, 400])
def test_worker_recovery_uses_real_transport_failure_classification(
    monkeypatch, status,
):
    from document_agent.processing import document_understanding as understanding

    @contextmanager
    def pages(*args, **kwargs):
        yield OwnedVersionPages(1, iter((PersistedPage(1, "extracted", TEXT),)))

    request = httpx.Request("POST", "https://api.gemini.com/")
    failure = APIStatusError(
        "synthetic", response=httpx.Response(status, request=request, headers={"Retry-After": "90"}),
        body={"error": {"code": "json_validate_failed"}} if status == 400 else {},
    )
    create = Mock(side_effect=failure)

    @contextmanager
    def client(**kwargs):
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setattr(llm_client, "Gemini", client)
    monkeypatch.setattr(understanding, "open_owned_version_pages", pages)
    fail = Mock(return_value=True)
    publish = Mock()
    monkeypatch.setattr(intelligence_worker, "fail_intelligence_job", fail)
    monkeypatch.setattr(intelligence_worker, "publish_intelligence", publish)
    assert not intelligence_worker.process_intelligence_job(CLAIM, lease_duration=LEASE, max_attempts=3)
    publish.assert_not_called()
    assert create.call_count == 1
    expected = {429: "rate_limit", 503: "provider", 401: "configuration", 400: "provider_rejected"}
    assert fail.call_args.kwargs["reason"] == expected[status]
    assert fail.call_args.kwargs["retryable"] == (status not in {400, 401})
    if status in {429, 503}:
        assert 89 < fail.call_args.kwargs["retry_after"].total_seconds() <= 90
    else:
        assert "retry_after" not in fail.call_args.kwargs


def test_worker_never_completes_a_partially_failed_job(monkeypatch):
    coverage = ProcessingCoverage(
        status="partial", total_pages=2, budget_limited=(),
        page_ranges=(
            PageCoverage(start_page=1, end_page=1, status="examined"),
            PageCoverage(start_page=2, end_page=2, status="unprocessed"),
        ),
        failures=(BatchFailure(batch_number=2, pages=(2,), reason="invalid_response"),),
    )
    monkeypatch.setattr(intelligence_worker, "understand_document", Mock(return_value=SimpleNamespace(coverage=coverage)))
    publish = Mock()
    fail = Mock(return_value=True)
    monkeypatch.setattr(intelligence_worker, "publish_intelligence", publish)
    monkeypatch.setattr(intelligence_worker, "fail_intelligence_job", fail)
    assert not intelligence_worker.process_intelligence_job(CLAIM, lease_duration=LEASE, max_attempts=3)
    publish.assert_not_called()
    fail.assert_called_once_with(CLAIM, reason="invalid_response", retryable=True, max_attempts=3)


def test_lost_lease_interrupts_intelligence_and_cannot_publish(monkeypatch):
    from threading import Event

    lost = Event()

    @contextmanager
    def heartbeat(*args, **kwargs):
        yield lost

    def understand(*args, **kwargs):
        lost.set()
        llm_client.check_provider_cancelled()

    monkeypatch.setattr(intelligence_worker, "lease_heartbeat", heartbeat)
    monkeypatch.setattr(intelligence_worker, "understand_document", understand)
    publish, fail, defer = Mock(), Mock(), Mock()
    monkeypatch.setattr(intelligence_worker, "publish_intelligence", publish)
    monkeypatch.setattr(intelligence_worker, "fail_intelligence_job", fail)
    monkeypatch.setattr(intelligence_worker, "defer_intelligence_job", defer)
    assert not intelligence_worker.process_intelligence_job(CLAIM, lease_duration=LEASE, max_attempts=3)
    for write in (publish, fail, defer):
        write.assert_not_called()


@pytest.mark.parametrize("publication", ["current", "partial", "malformed", "outdated"])
def test_backfill_validates_existing_profile_before_reusing_it(monkeypatch, publication):
    session = _mock_session(monkeypatch)
    profile = _profile()
    if publication == "partial":
        profile = profile.model_copy(update={"coverage": ProcessingCoverage(
            status="partial", total_pages=2, budget_limited=(), failures=(),
            page_ranges=(
                PageCoverage(start_page=1, end_page=1, status="examined"),
                PageCoverage(start_page=2, end_page=2, status="missing"),
            ),
        )})
    payload = profile.model_dump(mode="json")
    if publication == "malformed":
        payload["key_facts"] = [{"unauthorized": "synthetic"}]
    session.scalars.return_value.all.return_value = [REQUEST.version_id]
    row = SimpleNamespace(
        document_id=REQUEST.document_id, id=REQUEST.version_id, owner_id=REQUEST.owner_id,
        job_owner=REQUEST.owner_id, has_pages=True, readable=True, status="completed",
        current=publication != "outdated", profile=payload, source_fingerprint=profile.source_fingerprint,
        coverage_status=profile.coverage.status,
    )
    session.execute.side_effect = [
        Mock(**{"all.return_value": [row]}),
        Mock(**{"scalar_one_or_none.return_value": REQUEST.version_id}),
    ]
    report = repository.schedule_intelligence_backfill(owner_id=REQUEST.owner_id, dry_run=False)
    if publication in {"current", "partial"}:
        assert report.already_current == 1 and report.scheduled == 0
        assert session.execute.call_count == 1
    else:
        assert report.already_current == 0 and report.scheduled == 1
        query = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
        assert "ON CONFLICT (version_id) DO UPDATE" in str(query)
        assert "RETURNING document_intelligence.version_id" in str(query)
        assert query.params["status"] == "pending"


def test_extraction_claim_deferral_publication_and_reuse_with_shared_transport(monkeypatch):
    from document_agent.processing import document_understanding as understanding, provider_quota
    from document_agent.processing.answer_generation import generate_grounded_answer

    session = _mock_session(monkeypatch)
    monkeypatch.setattr(worker, "session_scope", repository.session_scope)
    monkeypatch.setattr(worker, "persist_page_results", Mock(return_value=True))
    session.execute.side_effect = [
        Mock(**{"one_or_none.return_value": SimpleNamespace(owner_id=REQUEST.owner_id, readable=True)}),
        Mock(**{"scalar_one_or_none.return_value": REQUEST.version_id}),
        SimpleNamespace(rowcount=1),
    ]
    extraction = worker.ClaimedJob(
        1, REQUEST.version_id, REQUEST.document_id, REQUEST.owner_id, "synthetic.txt", "extraction-token", 1,
    )
    assert worker.complete_job(extraction, [worker.PageExtractionResult(1, TEXT, "extracted")])
    queue = session.execute.call_args_list[1].args[0].compile(dialect=postgresql.dialect())
    assert "ON CONFLICT (version_id) DO UPDATE" in str(queue)
    assert queue.params["version_id"] == REQUEST.version_id
    assert queue.params["owner_id"] == REQUEST.owner_id and queue.params["status"] == "pending"

    now = datetime(2026, 12, 9, tzinfo=timezone.utc)
    job = SimpleNamespace(status="pending", attempt_count=0, owner_id=REQUEST.owner_id,
                          version_id=REQUEST.version_id, queued_at=now - timedelta(seconds=5))
    session.execute.side_effect = [Mock(**{"one_or_none.return_value": (job, REQUEST.document_id, now)})]
    claim = repository.claim_intelligence_job(lease_duration=LEASE, max_attempts=3)
    assert (claim.request, claim.attempt, job.status, job.lease_expires_at) == (
        REQUEST, 1, "processing", now + LEASE,
    )
    sql = str(session.execute.call_args.args[0].compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE OF document_intelligence SKIP LOCKED" in sql
    assert "extracted_pages.version_id = versions.id" in sql
    assert "document_intelligence.owner_id = documents.owner_id" in sql

    source_open = False

    @contextmanager
    def pages(document_id, *, version_id, owner_id, session=None):
        nonlocal source_open
        assert (document_id, version_id, owner_id) == (REQUEST.document_id, REQUEST.version_id, REQUEST.owner_id)
        source_open = True
        try:
            yield OwnedVersionPages(1, iter((PersistedPage(1, "extracted", TEXT),)))
        finally:
            source_open = False

    monkeypatch.setattr(understanding, "open_owned_version_pages", pages)
    monkeypatch.setattr(repository, "open_owned_version_pages", pages)
    profile = _profile()
    evidence = profile.key_facts[0].evidence
    response = {
        "status": "identified", "category": "Manufacturing", "document_type": "Stock inventory",
        "title": "Plant inventory", "purpose": None, "context": None, "summary": "Stock references.",
        "languages": [], "topics": ["Stock"], "entities": [], "available_information": [],
        "sections": [], "key_facts": [
            {"label": "Part reference", "value": "AX-7/04", "evidence": {
                "page_number": 1, "quote": evidence.quote,
            }},
        ], "supporting_quotes": [],
    }
    sent = []

    def create(**kwargs):
        assert not source_open
        schema = kwargs["response_format"]["json_schema"]
        assert schema["strict"] and kwargs["max_completion_tokens"] <= 4096
        sent.append(schema["name"])
        if schema["name"] == "grounded_answer":
            payload = {"answer": None, "insufficient_evidence": True}
        else:
            assert json.loads(kwargs["messages"][1]["content"]) == {"pages": [{"page_number": 1, "text": TEXT}]}
            payload = response
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=511, completion_tokens=127, total_tokens=638),
        )

    @contextmanager
    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        yield SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(provider_quota, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setenv("GEMINI_LOCAL_RPM", "1")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic")
    monkeypatch.setattr(llm_client, "Gemini", client)
    assert generate_grounded_answer("What is in the inventory?", []).insufficient_evidence

    session.execute.side_effect = [SimpleNamespace(rowcount=1)]
    assert not intelligence_worker.process_intelligence_job(claim, lease_duration=LEASE, max_attempts=3)
    deferred = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert deferred.params["status"] == "pending" and deferred.params["failure_reason"] == "admission_deferred"
    assert "attempt_count=(document_intelligence.attempt_count -" in str(deferred)
    assert next(value for value in deferred.params.values() if isinstance(value, timedelta)) >= timedelta(seconds=59)
    assert sent == ["grounded_answer"]

    clock.now += 61
    job.attempt_count = 0  # Mimic the committed deferral UPDATE in this repository mock.
    session.execute.side_effect = [
        Mock(**{"one_or_none.return_value": (job, REQUEST.document_id, now + timedelta(seconds=61))}),
        SimpleNamespace(rowcount=1),
    ]
    session.scalar.side_effect = [REQUEST.document_id, REQUEST.version_id, REQUEST.version_id]
    retry = repository.claim_intelligence_job(lease_duration=LEASE, max_attempts=3)
    assert retry.attempt == claim.attempt and retry.token != claim.token
    assert intelligence_worker.process_intelligence_job(retry, lease_duration=LEASE, max_attempts=3)
    published = session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
    assert "search_vector=" in str(published) and "claim_token =" in str(published)
    assert published.params["status"] == "completed"
    assert published.params["source_fingerprint"] == profile.source_fingerprint
    assert published.params["profile"]["key_facts"][0]["evidence"] == evidence.model_dump()
    assert published.params["search_metadata"]["exact_values"] == ["ax-7/04"]

    stored = SimpleNamespace(
        document_id=REQUEST.document_id, id=REQUEST.version_id, owner_id=REQUEST.owner_id,
        job_owner=REQUEST.owner_id, status="completed", has_pages=True, readable=True, current=True,
        profile=published.params["profile"], source_fingerprint=profile.source_fingerprint, coverage_status="complete",
    )
    session.scalars.return_value.all.return_value = [REQUEST.version_id]
    session.execute.side_effect = [Mock(**{"all.return_value": [stored]})]
    report = repository.schedule_intelligence_backfill(dry_run=False, owner_id=REQUEST.owner_id)
    assert (report.already_current, report.scheduled) == (1, 0)
    assert sent == ["grounded_answer", "document_understanding"]
