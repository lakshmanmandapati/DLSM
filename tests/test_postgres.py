"""PostgreSQL integration tests isolated to document_library_test."""

import hashlib
import json
import multiprocessing
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from threading import Barrier, Event
from typing import Iterator
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, or_, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session
from unittest.mock import patch

from document_agent.documents.catalogue import (
    CatalogueError,
    add_document,
    add_version,
    count_documents_by_collection,
    create_collection,
    delete_document,
    get_document_by_id,
    list_versions,
    update_document,
)
from document_agent.db.database import (
    DatabaseConfigurationError,
    check_connection,
    get_engine,
)
from document_agent.db.db_models import (
    CollectionModel,
    DocumentModel,
    ExtractedPageModel,
    ProcessingJobModel,
    ResearchRunModel,
    UserModel,
    UserSessionModel,
    VerifiedKnowledgeModel,
    VersionModel,
)
from document_agent.db.json_migration import JSONMigrationError, migrate_json_catalogue
from document_agent.documents.importer import import_file
from document_agent.db.postgres_catalogue import (
    PostgresCatalogueError,
    insert_document as insert_postgres_document,
    storage_path_is_referenced,
)
from python_fundamental.psycopg_examples import (
    demonstrate_rollback,
    find_document,
    find_document_by_name,
    insert_document as psycopg_insert_document,
    list_document_names,
    update_document_name as psycopg_update_document_name,
)
from python_fundamental.sqlalchemy_examples import (
    demonstrate_orm_rollback,
    insert_document as orm_insert_document,
    lookup_document,
    update_document_name as orm_update_document_name,
)
from document_agent.processing.page_extractor import PageExtractionResult
from document_agent.processing.provider_quota import _LIMITS
from document_agent.processing.shared_provider_quota import SharedProviderQuota
from document_agent.processing.worker import (
    ClaimedJob,
    RecoveryResult,
    claim_pending_job,
    complete_job,
    handle_processing_failure,
    process_claimed_job,
    persist_page_results,
    recover_expired_jobs,
    renew_job_lease,
    run_worker,
)


def _reserve_shared_quota(quota: SharedProviderQuota, prompt: int = 15, completion: int = 10):
    return quota.reserve(prompt, completion, deadline=time.monotonic() + 5, check=lambda: None)


def _compete_for_shared_quota(barrier, results) -> None:
    barrier.wait(timeout=10)
    reservation, reason, _ = _reserve_shared_quota(SharedProviderQuota())
    results.put((reservation is not None, reason))


@pytest.fixture
def provider_quota_scope(db_engine, monkeypatch):
    scope = f"quota_test_{uuid4().hex}"
    monkeypatch.setenv("GEMINI_QUOTA_SCOPE", scope)
    for name, *_ in _LIMITS:
        monkeypatch.setenv(f"GEMINI_SHARED_{name}", "0")
    monkeypatch.setenv("GEMINI_SHARED_RPM", "1")
    monkeypatch.setenv("GEMINI_SHARED_TPM", "100000")
    yield scope
    with db_engine.begin() as connection:
        for used_scope in (scope, f"{scope}_other"):
            connection.execute(text("DELETE FROM provider_quota_reservations WHERE scope = :scope"), {"scope": used_scope})
            connection.execute(text("DELETE FROM provider_quota_scopes WHERE scope = :scope"), {"scope": used_scope})


def test_provider_quota_competing_processes(db_engine, provider_quota_scope):
    # Create the scope before racing to isolate the row-lock admission path.
    with db_engine.begin() as connection:
        connection.execute(text("INSERT INTO provider_quota_scopes (scope) VALUES (:scope)"),
                           {"scope": provider_quota_scope})
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    results = context.Queue()
    processes = [context.Process(target=_compete_for_shared_quota, args=(barrier, results)) for _ in range(2)]
    try:
        for process in processes:
            process.start()
        outcomes = [results.get(timeout=15) for _ in processes]
        assert outcomes.count((True, None)) == outcomes.count((False, "rpm")) == 1
        for process in processes:
            process.join(timeout=5)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        results.close()

    # Both processes exited without settling. A newly started coordinator
    # still sees the reservation and can't use the same allowance.
    assert _reserve_shared_quota(SharedProviderQuota())[1] == "rpm"


def test_provider_quota_settlement_retains_tokens_and_expires(db_engine, provider_quota_scope, monkeypatch):
    monkeypatch.setenv("GEMINI_SHARED_RPM", "0")
    monkeypatch.setenv("GEMINI_SHARED_TPM", "60")
    quota = SharedProviderQuota()
    first, _, _ = _reserve_shared_quota(quota)
    assert first is not None
    quota.settle(first, dispatched=True, usage=None)
    second, _, _ = _reserve_shared_quota(quota)
    assert second is not None
    quota.settle(second, dispatched=True, usage=SimpleNamespace(prompt_tokens=25, completion_tokens=15))
    assert _reserve_shared_quota(SharedProviderQuota(), 1, 1)[1] == "tpm"
    with db_engine.begin() as connection:
        assert connection.execute(text("""
            SELECT total, settled FROM provider_quota_reservations WHERE scope = :scope ORDER BY total
        """), {"scope": provider_quota_scope}).all() == [(25, True), (40, True)]
        connection.execute(text("""
            UPDATE provider_quota_reservations SET accounted_at = accounted_at - 86401 WHERE scope = :scope
        """), {"scope": provider_quota_scope})
    unused, _, _ = _reserve_shared_quota(quota)
    assert unused is not None
    quota.settle(unused, dispatched=False, usage=None)
    with db_engine.connect() as connection:
        assert connection.execute(text("""
            SELECT count(*) FROM provider_quota_reservations WHERE scope = :scope
        """), {"scope": provider_quota_scope}).scalar_one() == 0


def test_provider_quota_cooldown_survives_restart_and_is_scope_isolated(provider_quota_scope, monkeypatch):
    quota = SharedProviderQuota()
    assert quota.cooldown(60) > 58
    fresh_quota = SharedProviderQuota()
    assert fresh_quota.cooldown(1) > 55
    assert _reserve_shared_quota(fresh_quota)[1] == "cooldown"
    monkeypatch.setenv("GEMINI_QUOTA_SCOPE", f"{provider_quota_scope}_other")
    assert _reserve_shared_quota(quota)[0] is not None


def test_provider_quota_rejects_mismatched_allowances_in_same_scope(provider_quota_scope, monkeypatch):
    assert _reserve_shared_quota(SharedProviderQuota())[0] is not None
    monkeypatch.setenv("GEMINI_SHARED_RPM", "10")
    with pytest.raises(ValueError, match="same allowances"):
        _reserve_shared_quota(SharedProviderQuota())


def test_durable_research_checkpoint_resumes_after_coordinator_restart(db_engine):
    import hashlib

    from document_agent.api.research_contracts import ActivityEvent, ResearchSubmission
    from document_agent.api.research_runs import ResearchCoordinator, _Run
    from document_agent.processing.research_result import ResearchContinuation
    from test_research_execution import plan as make_plan

    with Session(db_engine) as session:
        owner = UserModel(username=f"stage7-test-{uuid4().hex}", password_hash="argon2id-test-hash")
        session.add(owner)
        session.flush()
        auth_session = UserSessionModel(
            user_id=owner.id, token_hash=hashlib.sha256(uuid4().bytes).hexdigest(),
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        session.add(auth_session)
        session.commit()
        owner_id, session_id = owner.id, auth_session.id

    request = ResearchSubmission(question="List out all ACK Numbers")
    fingerprint = hashlib.sha256(request.model_dump_json().encode()).hexdigest()
    key = uuid4()
    plan = make_plan().model_copy(update={
        "scope": make_plan().scope.model_copy(update={"owner_id": owner_id}),
    })
    cursor = ResearchContinuation(token=secrets.token_urlsafe(32))
    first = ResearchCoordinator(enforce_single_process=False, durable=True)
    run = _Run(
        id=uuid4(), owner=owner_id, session_id=session_id, request=request,
        request_fingerprint=fingerprint, idempotency_key=key, expires=time.monotonic() + 300,
        state="awaiting_continuation", purpose="research", work_purpose="research", revision=4,
        plan=plan, token=cursor,
    )
    run.events.append(ActivityEvent(sequence=1, kind="research_started", at=datetime.now(timezone.utc)))
    run.sequence = 1
    first._persist(run)
    first.close()

    restarted = ResearchCoordinator(enforce_single_process=False, durable=True)
    # Keep the restored job queued so the test can inspect its durable recovery state.
    restarted._closed = True
    restarted._restore_owner(owner_id)
    recovered = restarted._runs[run.id]
    assert recovered.request == request
    assert recovered.idempotency_key == key
    assert recovered.plan == plan and recovered.token == cursor
    assert recovered.state == "queued" and recovered.restart_count == 1
    assert recovered.events[-1].kind == "research_restarted"
    assert not recovered.pages and recovered.preview is None
    with Session(db_engine) as session:
        checkpoint = session.get(ResearchRunModel, run.id)
        assert checkpoint is not None and checkpoint.state == "queued"
        assert checkpoint.restart_count == 1 and checkpoint.idempotency_key == key
        assert checkpoint.continuation_token == cursor.token and checkpoint.plan is not None
    restarted.close()


def test_research_engine_cursor_is_recovered_from_postgres(db_engine):
    from document_agent.processing import research
    from document_agent.processing.research_plan import ResearchBudget
    from document_agent.processing.research_result import ResearchContinuation, ResearchTarget
    from document_agent.processing.research_tools import ManifestSeal, SourceStamp
    from test_research_execution import plan as make_plan

    with Session(db_engine) as session:
        owner = UserModel(username=f"stage7-test-{uuid4().hex}", password_hash="argon2id-test-hash")
        session.add(owner)
        session.commit()
        owner_id = owner.id

    plan = make_plan(budget=ResearchBudget(documents_per_batch=1)).model_copy(update={
        "scope": make_plan(budget=ResearchBudget(documents_per_batch=1)).scope.model_copy(
            update={"owner_id": owner_id},
        ),
    })
    fingerprint = hashlib.sha256(plan.model_dump_json().encode()).hexdigest()
    state = research._Run(plan, fingerprint)
    state.ceilings = (3, 33)
    state.seal = ManifestSeal(3, 33, 1, 1, 1, 9191)
    state.pending.append(ResearchTarget(document_id=1, version_id=11, name="Register.txt"))
    state.documents[(1, 11)] = research._Document(
        state.pending[0], stamp=SourceStamp(1, 1, 8181), pages={1: "ACK-100"},
    )

    with research.durable_continuation_checkpoints(True):
        token = research._save(state)
        assert token is not None
        research._RUNS.pop(token.token)
        resumed = research._resume(plan, fingerprint, token)
        assert resumed.ceilings == (3, 33)
        assert resumed.pending[0].name == "Register.txt"
        assert resumed.documents[(1, 11)].pages == {1: "ACK-100"}
        research.discard_research_continuation(plan, token)


@pytest.fixture(scope="session")
def db_engine():
    original_environment = os.environ.get("DOCUMENT_LIBRARY_ENV")
    os.environ["DOCUMENT_LIBRARY_ENV"] = "test"
    engine = None
    try:
        try:
            engine = get_engine("test")
        except DatabaseConfigurationError as error:
            pytest.skip(f"PostgreSQL integration setup required: {error}")
        if engine.url.database != "document_library_test":
            pytest.fail(
                "Refusing database integration tests outside document_library_test."
            )
        try:
            with engine.connect() as connection:
                current_database, server_version = connection.exec_driver_sql(
                    """
                    SELECT current_database(),
                           current_setting('server_version_num')::integer
                    """
                ).one()
        except SQLAlchemyError as error:
            pytest.skip(
                "PostgreSQL integration setup required: "
                f"document_library_test is unavailable ({error})."
            )
        if current_database != "document_library_test":
            pytest.fail("Connected database is not document_library_test.")
        if server_version // 10000 != 18:
            pytest.skip(
                "PostgreSQL 18 is required for database integration tests; "
                f"connected server version is {server_version // 10000}."
            )

        config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
        with engine.connect() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        yield engine
    finally:
        if engine is not None:
            engine.dispose()
        if original_environment is None:
            os.environ.pop("DOCUMENT_LIBRARY_ENV", None)
        else:
            os.environ["DOCUMENT_LIBRARY_ENV"] = original_environment


@pytest.fixture(autouse=True)
def remove_test_records(db_engine) -> Iterator[None]:
    yield
    with Session(db_engine) as session:
        user_ids = select(UserModel.id).where(
            UserModel.username.like("stage7-test-%")
        )
        document_ids = select(DocumentModel.id).where(
            or_(
                DocumentModel.name.like("stage4-test-%"),
                DocumentModel.owner_id.in_(user_ids),
            )
        )
        version_ids = select(VersionModel.id).where(
            VersionModel.document_id.in_(document_ids)
        )
        session.execute(
            delete(ExtractedPageModel).where(
                ExtractedPageModel.version_id.in_(version_ids)
            )
        )
        session.execute(
            delete(ProcessingJobModel).where(
                ProcessingJobModel.version_id.in_(version_ids)
            )
        )
        session.execute(
            delete(VersionModel).where(VersionModel.document_id.in_(document_ids))
        )
        session.execute(delete(DocumentModel).where(DocumentModel.id.in_(document_ids)))
        session.execute(
            delete(UserSessionModel).where(UserSessionModel.user_id.in_(user_ids))
        )
        session.execute(delete(UserModel).where(UserModel.id.in_(user_ids)))
        session.execute(
            delete(CollectionModel).where(
                CollectionModel.name.like("stage4-test-%")
            )
        )
        session.commit()


def _unique_name(suffix: str) -> str:
    return f"stage4-test-{suffix}-{uuid4().hex}"


def _migrate(engine, action, revision: str) -> None:
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    with engine.connect() as connection:
        config.attributes["connection"] = connection
        action(config, revision)


def test_database_connectivity_reports_version_role_and_database() -> None:
    info = check_connection("test")

    assert "PostgreSQL" in info["version"]
    assert info["current_database"] == "document_library_test"
    assert info["current_user"] == os.getenv("POSTGRES_USER", "document_app")


def test_catalogue_crud_and_collection_version_relationships() -> None:
    collection_name = _unique_name("collection")
    collection = create_collection(collection_name, "test group")
    name = _unique_name("document")
    document, error = add_document(name, "TXT")

    assert error is None
    assert document is not None
    linked = update_document(document["id"], collection_id=collection["id"])
    assert linked is not None
    assert linked["collection_id"] == collection["id"]
    assert next(
        row["document_count"]
        for row in count_documents_by_collection()
        if row["id"] == collection["id"]
    ) == 1
    assert get_document_by_id(document["id"])["name"] == name

    version = add_version(
        document["id"],
        file_size=12,
        sha256=None,
        page_count=None,
        storage_path=None,
    )
    assert version["version_number"] == 1
    assert list_versions(document["id"])[0]["id"] == version["id"]
    assert delete_document(document["id"])
    assert list_versions(document["id"]) == []


def test_owned_additional_version_is_queued_but_ownerless_version_is_not(
    db_engine,
) -> None:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        owned_document = DocumentModel(
            name=_unique_name("stage8-owned-version"),
            file_type="TXT",
            owner_id=owner.id,
        )
        legacy_document = DocumentModel(
            name=_unique_name("stage8-ownerless-version"),
            file_type="TXT",
        )
        session.add_all((owned_document, legacy_document))
        session.commit()
        owned_document_id = owned_document.id
        legacy_document_id = legacy_document.id
        owner_id = owner.id

    owned_version = add_version(
        owned_document_id,
        file_size=10,
        sha256=hashlib.sha256(b"owned version").hexdigest(),
        page_count=1,
        storage_path=f"{uuid4().hex}.txt",
    )
    legacy_version = add_version(
        legacy_document_id,
        file_size=12,
        sha256=hashlib.sha256(b"legacy version").hexdigest(),
        page_count=1,
        storage_path=f"{uuid4().hex}.txt",
    )

    with Session(db_engine) as session:
        job = session.scalar(
            select(ProcessingJobModel).where(
                ProcessingJobModel.version_id == owned_version["id"]
            )
        )
        legacy_job = session.scalar(
            select(ProcessingJobModel.id).where(
                ProcessingJobModel.version_id == legacy_version["id"]
            )
        )
        assert job is not None
        assert job.status == "pending"
        assert job.version.document.owner.id == owner_id
        assert legacy_job is None


def test_database_constraints_reject_invalid_values() -> None:
    invalid_name = _unique_name("invalid")
    with psycopg.connect(
        get_engine("test").url.set(drivername="postgresql").render_as_string(
            hide_password=False
        )
    ) as connection:
        with connection.cursor() as cursor:
            with pytest.raises(psycopg.errors.CheckViolation):
                cursor.execute(
                    """
                    INSERT INTO documents (name, file_type)
                    VALUES (%s, %s)
                    """,
                    (invalid_name, "DOCX"),
                )
        connection.rollback()

    collection_name = _unique_name("unique")
    create_collection(collection_name)
    with pytest.raises(CatalogueError):
        create_collection(collection_name)


def test_psycopg_queries_are_parameterized_and_writes_commit() -> None:
    original_name = _unique_name("psycopg")
    document_id = psycopg_insert_document(original_name, "TXT", "test")

    assert find_document(document_id, "test")["name"] == original_name
    assert find_document_by_name("' OR 1=1 --", "test") is None
    assert any(row["id"] == document_id for row in list_document_names("test"))

    updated_name = _unique_name("updated")
    assert psycopg_update_document_name(document_id, updated_name, "test")
    assert find_document(document_id, "test")["name"] == updated_name


def test_psycopg_transaction_rollback_reverts_first_write() -> None:
    assert demonstrate_rollback("test")


def test_stage3_importer_persists_metadata_and_version_in_postgres(
    tmp_path: Path,
) -> None:
    import_dir = tmp_path / "incoming"
    storage_dir = tmp_path / "managed"
    import_dir.mkdir()
    source = import_dir / "stage4-test-import.txt"
    source.write_text("shared import workflow", encoding="utf-8")

    outcome = import_file(
        source,
        import_dir=import_dir,
        storage_dir=storage_dir,
    )

    assert outcome.status == "imported"
    assert outcome.document is not None
    assert get_document_by_id(outcome.document["id"])["sha256"]
    assert (storage_dir / outcome.document["storage_path"]).read_text(
        encoding="utf-8"
    ) == "shared import workflow"
    assert len(list_versions(outcome.document["id"])) == 1


def test_import_write_failure_cleans_copy_but_preserves_referenced_storage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.db.postgres_catalogue as postgres_catalogue

    import_dir = tmp_path / "incoming"
    storage_dir = tmp_path / "managed"
    import_dir.mkdir()
    content = b"database write failure after copy"
    source = import_dir / f"{_unique_name('failed-write')}.txt"
    source.write_bytes(content)
    stored_name = f"{hashlib.sha256(content).hexdigest()}.txt"
    referenced = insert_postgres_document(
        _unique_name("referenced"),
        "TXT",
        sha256="d" * 64,
        storage_path=stored_name,
    )

    def fail_insert(*args, **kwargs):
        raise PostgresCatalogueError("injected insert failure")

    monkeypatch.setattr(postgres_catalogue, "insert_document", fail_insert)
    with pytest.raises(CatalogueError, match="injected insert failure"):
        import_file(source, import_dir=import_dir, storage_dir=storage_dir)

    assert storage_path_is_referenced(stored_name)
    assert (storage_dir / stored_name).read_bytes() == content
    assert get_document_by_id(referenced["id"])["storage_path"] == stored_name


def test_sqlalchemy_lookup_insert_update_and_session_lifecycle() -> None:
    name = _unique_name("orm")
    document_id = orm_insert_document(name, "MD", "test")

    document = lookup_document(document_id, "test")
    assert document is not None
    assert document.name == name

    updated_name = _unique_name("orm-updated")
    assert orm_update_document_name(document_id, updated_name, "test")
    assert lookup_document(document_id, "test").name == updated_name


def test_sqlalchemy_session_rolls_back_and_closes_after_constraint_failure(
    db_engine,
) -> None:
    with pytest.raises(IntegrityError):
        demonstrate_orm_rollback("test")

    with Session(db_engine) as session:
        rows = session.scalars(
            select(CollectionModel).where(
                CollectionModel.name.like("stage4-orm-rollback-%")
            )
        ).all()
    assert rows == []


def test_json_migration_preserves_ids_and_file_references_idempotently(
    tmp_path: Path,
) -> None:
    import_dir = tmp_path / "data"
    storage_dir = import_dir / "documents"
    storage_dir.mkdir(parents=True)
    stored_path = storage_dir / "stage4-test-preserved.txt"
    stored_path.write_text("original managed file", encoding="utf-8")
    catalogue_path = import_dir / "catalogue.json"
    record = {
        "id": 987654,
        "name": _unique_name("json"),
        "file_type": "TXT",
        "file_size": stored_path.stat().st_size,
        "sha256": "a" * 64,
        "imported_at": "2026-01-02T03:04:05+00:00",
        "status": "available",
        "page_count": None,
        "storage_path": stored_path.name,
    }
    catalogue_path.write_text(
        json.dumps([record]),
        encoding="utf-8",
    )
    backup_bytes = catalogue_path.read_bytes()

    first = migrate_json_catalogue(catalogue_path, storage_dir=storage_dir)
    second = migrate_json_catalogue(catalogue_path, storage_dir=storage_dir)

    assert first.imported == 1
    assert second.imported == 0
    assert second.already_present == 1
    assert catalogue_path.read_bytes() == backup_bytes
    migrated = get_document_by_id(record["id"])
    assert migrated is not None
    assert migrated["name"] == record["name"]
    assert migrated["storage_path"] == stored_path.name
    assert stored_path.read_text(encoding="utf-8") == "original managed file"
    assert len(list_versions(record["id"])) == 1


def test_json_migration_rejects_missing_managed_file_reference(
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "documents"
    storage_dir.mkdir()
    catalogue_path = tmp_path / "catalogue.json"
    record = {
        "id": 987655,
        "name": _unique_name("missing-file"),
        "file_type": "TXT",
        "file_size": 12,
        "sha256": "c" * 64,
        "imported_at": "2026-01-02T03:04:05+00:00",
        "status": "available",
        "page_count": None,
        "storage_path": "missing-managed-file.txt",
    }
    catalogue_path.write_text(json.dumps([record]), encoding="utf-8")

    with pytest.raises(JSONMigrationError, match="missing or unsafe"):
        migrate_json_catalogue(catalogue_path, storage_dir=storage_dir)

    assert get_document_by_id(record["id"]) is None


def test_json_migration_rejects_conflicting_existing_document_id(
    tmp_path: Path,
) -> None:
    existing_name = _unique_name("existing")
    existing, error = add_document(existing_name, "TXT")
    assert error is None
    assert existing is not None
    catalogue_path = tmp_path / "catalogue.json"
    record = {
        "id": existing["id"],
        "name": _unique_name("conflict"),
        "file_type": "TXT",
        "file_size": 0,
        "sha256": "",
        "imported_at": existing["imported_at"],
        "status": "available",
        "page_count": None,
        "storage_path": "",
    }
    catalogue_path.write_text(json.dumps([record]), encoding="utf-8")

    with pytest.raises(JSONMigrationError, match="exists with different data"):
        migrate_json_catalogue(catalogue_path, storage_dir=tmp_path / "documents")

    assert get_document_by_id(existing["id"])["name"] == existing_name


def test_second_alembic_migration_preserves_existing_document(db_engine) -> None:
    name = _unique_name("migration")
    document_id, error = add_document(name, "CSV")
    assert error is None

    _migrate(db_engine, command.downgrade, "0001_initial")
    _migrate(db_engine, command.upgrade, "head")

    with Session(db_engine) as session:
        document = session.get(DocumentModel, document_id["id"])
        assert document is not None
        assert document.name == name
        assert document.description is None


def test_stage7_migration_preserves_legacy_document_without_assigning_owner(
    db_engine,
) -> None:
    name = _unique_name("stage7-legacy")
    storage_path = f"{uuid4().hex}.txt"
    document_id = None

    _migrate(db_engine, command.downgrade, "0002_description")
    try:
        with db_engine.begin() as connection:
            document_id = connection.execute(
                text(
                    """
                    INSERT INTO documents (name, file_type, file_size, storage_path)
                    VALUES (:name, 'TXT', 17, :storage_path)
                    RETURNING id
                    """
                ),
                {"name": name, "storage_path": storage_path},
            ).scalar_one()
            connection.execute(
                text(
                    """
                    INSERT INTO versions
                        (document_id, version_number, file_size, storage_path)
                    VALUES (:document_id, 1, 17, :storage_path)
                    """
                ),
                {"document_id": document_id, "storage_path": storage_path},
            )

        _migrate(db_engine, command.upgrade, "head")
        with Session(db_engine) as session:
            document = session.get(DocumentModel, document_id)
            versions = session.scalars(
                select(VersionModel).where(
                    VersionModel.document_id == document_id
                )
            ).all()
            assert document is not None
            assert document.owner_id is None
            assert document.name == name
            assert document.storage_path == storage_path
            assert len(versions) == 1
            assert versions[0].storage_path == storage_path
    finally:
        _migrate(db_engine, command.upgrade, "head")


def test_stage7_downgrade_refuses_to_lose_ownership_or_duplicate_hashes(
    db_engine,
) -> None:
    now = datetime.now(timezone.utc)
    owner_a = UserModel(
        username=f"stage7-test-{uuid4().hex}",
        password_hash="argon2id-test-hash-a",
    )
    owner_b = UserModel(
        username=f"stage7-test-{uuid4().hex}",
        password_hash="argon2id-test-hash-b",
    )
    with Session(db_engine) as session:
        session.add_all((owner_a, owner_b))
        session.flush()
        document_a = DocumentModel(
            name=_unique_name("downgrade-a"),
            file_type="TXT",
            file_size=10,
            sha256="d" * 64,
            storage_path=f"downgrade-a-{uuid4().hex}.txt",
            owner_id=owner_a.id,
        )
        document_b = DocumentModel(
            name=_unique_name("downgrade-b"),
            file_type="TXT",
            file_size=10,
            sha256="d" * 64,
            storage_path=f"downgrade-b-{uuid4().hex}.txt",
            owner_id=owner_b.id,
        )
        session.add_all((document_a, document_b))
        session.flush()
        session.add_all(
            (
                UserSessionModel(
                    user_id=owner_a.id,
                    token_hash="a" * 64,
                    created_at=now,
                    expires_at=now + timedelta(hours=1),
                ),
                UserSessionModel(
                    user_id=owner_b.id,
                    token_hash="b" * 64,
                    created_at=now,
                    expires_at=now + timedelta(hours=1),
                ),
                VersionModel(
                    document_id=document_a.id,
                    version_number=1,
                    file_size=10,
                    sha256="d" * 64,
                    storage_path=document_a.storage_path,
                ),
                VersionModel(
                    document_id=document_b.id,
                    version_number=1,
                    file_size=10,
                    sha256="d" * 64,
                    storage_path=document_b.storage_path,
                ),
            )
        )
        session.commit()
        user_ids = (owner_a.id, owner_b.id)
        document_ids = (document_a.id, document_b.id)
        storage_paths = (document_a.storage_path, document_b.storage_path)

    with pytest.raises(RuntimeError, match="Cannot downgrade Stage 7") as error:
        _migrate(db_engine, command.downgrade, "0002_description")
    assert "document ownership would be lost" in str(error.value)
    assert "document hashes are not globally unique" in str(error.value)

    with db_engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
        )
    with Session(db_engine) as session:
        users = [session.get(UserModel, user_id) for user_id in user_ids]
        documents = [
            session.get(DocumentModel, document_id)
            for document_id in document_ids
        ]
        assert all(user is not None for user in users)
        assert all(document is not None for document in documents)
        assert [document.owner_id for document in documents] == list(user_ids)
        assert [document.sha256 for document in documents] == ["d" * 64] * 2
        assert [document.storage_path for document in documents] == list(
            storage_paths
        )
        versions = session.scalars(
            select(VersionModel)
            .where(VersionModel.document_id.in_(document_ids))
            .order_by(VersionModel.document_id)
        ).all()
        assert [version.storage_path for version in versions] == list(storage_paths)
        assert session.scalar(
            select(UserSessionModel.id).where(
                UserSessionModel.user_id == user_ids[0]
            )
        ) is not None
        assert session.scalar(
            select(UserSessionModel.id).where(
                UserSessionModel.user_id == user_ids[1]
            )
        ) is not None


def test_processing_job_and_pages_reference_version_and_owner(db_engine) -> None:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document = DocumentModel(
            name=_unique_name("stage8-processing"),
            file_type="PDF",
            file_size=100,
            storage_path=f"stage8-{uuid4().hex}.pdf",
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=document.file_size,
            storage_path=document.storage_path,
        )
        session.add(version)
        session.flush()
        job = ProcessingJobModel(version_id=version.id)
        pages = [
            ExtractedPageModel(
                version_id=version.id,
                page_number=1,
                extracted_text="Selectable page text.",
                status="extracted",
            ),
            ExtractedPageModel(
                version_id=version.id,
                page_number=2,
                extracted_text="OCR page text.",
                status="ocr_extracted",
            ),
        ]
        session.add_all([job, *pages])
        session.commit()
        job_id = job.id
        version_id = version.id
        owner_id = owner.id

    with Session(db_engine) as session:
        stored_job = session.get(ProcessingJobModel, job_id)
        assert stored_job is not None
        assert stored_job.status == "pending"
        assert stored_job.attempt_count == 0
        assert stored_job.created_at.tzinfo is not None
        assert stored_job.updated_at.tzinfo is not None
        assert stored_job.version.id == version_id
        assert stored_job.version.document.owner.id == owner_id
        assert not hasattr(stored_job, "owner_id")

        stored_pages = session.scalars(
            select(ExtractedPageModel)
            .where(ExtractedPageModel.version_id == version_id)
            .order_by(ExtractedPageModel.page_number)
        ).all()
        assert [page.page_number for page in stored_pages] == [1, 2]
        assert [page.status for page in stored_pages] == [
            "extracted",
            "ocr_extracted",
        ]
        assert [page.extracted_text for page in stored_pages] == [
            "Selectable page text.",
            "OCR page text.",
        ]


def test_processing_job_rejects_duplicate_version(db_engine) -> None:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document = DocumentModel(
            name=_unique_name("stage8-duplicate-job"),
            file_type="TXT",
            storage_path=f"stage8-{uuid4().hex}.txt",
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=0,
            storage_path=document.storage_path,
        )
        session.add(version)
        session.flush()
        session.add(ProcessingJobModel(version_id=version.id))
        session.commit()

        session.add(ProcessingJobModel(version_id=version.id))
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        jobs = session.scalars(
            select(ProcessingJobModel).where(
                ProcessingJobModel.version_id == version.id
            )
        ).all()
        assert len(jobs) == 1


def test_extracted_pages_reject_duplicate_page_but_allow_multiple_pages(
    db_engine,
) -> None:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document = DocumentModel(
            name=_unique_name("stage8-pages"),
            file_type="PDF",
            storage_path=f"stage8-{uuid4().hex}.pdf",
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=0,
            storage_path=document.storage_path,
        )
        session.add(version)
        session.flush()
        version_id = version.id
        session.add_all(
            (
                ExtractedPageModel(
                    version_id=version_id,
                    page_number=1,
                    extracted_text="Page one.",
                    status="extracted",
                ),
                ExtractedPageModel(
                    version_id=version_id,
                    page_number=2,
                    extracted_text=None,
                    status="unreadable",
                    error_description="No usable text.",
                ),
            )
        )
        session.commit()

        session.add(
            ExtractedPageModel(
                version_id=version_id,
                page_number=1,
                extracted_text="Duplicate page.",
                status="extracted",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
        session.rollback()

        pages = session.scalars(
            select(ExtractedPageModel)
            .where(ExtractedPageModel.version_id == version_id)
            .order_by(ExtractedPageModel.page_number)
        ).all()
        assert len(pages) == 2
        assert pages[1].status == "unreadable"
        assert pages[1].error_description == "No usable text."


def test_processing_migration_preserves_existing_versions_without_enqueuing(
    db_engine,
) -> None:
    _migrate(db_engine, command.downgrade, "0003_users_ownership")

    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document_name = _unique_name("stage8-existing")
        document_hash = hashlib.sha256(b"existing version").hexdigest()
        storage_path = f"existing-{uuid4().hex}.pdf"
        document_id = session.execute(
            text(
                """
                INSERT INTO documents
                    (name, file_type, file_size, sha256, storage_path, owner_id)
                VALUES (:name, 'PDF', 55, :sha256, :storage_path, :owner_id)
                RETURNING id
                """
            ),
            {
                "name": document_name,
                "sha256": document_hash,
                "storage_path": storage_path,
                "owner_id": owner.id,
            },
        ).scalar_one()
        version = VersionModel(
            document_id=document_id,
            version_number=1,
            file_size=55,
            sha256=document_hash,
            storage_path=storage_path,
        )
        session.add(version)
        session.commit()
        owner_id = owner.id
        version_id = version.id

    _migrate(db_engine, command.upgrade, "head")

    with Session(db_engine) as session:
        document = session.get(DocumentModel, document_id)
        version = session.get(VersionModel, version_id)
        assert document is not None
        assert version is not None
        assert document.owner_id == owner_id
        assert document.owner_document_number == 1
        assert version.document_id == document_id
        assert version.storage_path == storage_path
        assert session.scalar(
            select(ProcessingJobModel.id).where(
                ProcessingJobModel.version_id == version_id
            )
        ) is None


def test_owner_document_number_migration_backfills_by_owner_and_preserves_ids(
    db_engine,
) -> None:
    _migrate(db_engine, command.downgrade, "0005_processing_retry_schedule")
    try:
        with db_engine.begin() as connection:
            owner_a_id = connection.execute(
                text(
                    "INSERT INTO users (username, password_hash) "
                    "VALUES (:username, :password_hash) RETURNING id"
                ),
                {
                    "username": f"stage7-test-{uuid4().hex}",
                    "password_hash": "argon2id-test-hash",
                },
            ).scalar_one()
            owner_b_id = connection.execute(
                text(
                    "INSERT INTO users (username, password_hash) "
                    "VALUES (:username, :password_hash) RETURNING id"
                ),
                {
                    "username": f"stage7-test-{uuid4().hex}",
                    "password_hash": "argon2id-test-hash",
                },
            ).scalar_one()

            existing_documents = []
            for name, owner_id in (
                (_unique_name("number-a1"), owner_a_id),
                (_unique_name("number-b1"), owner_b_id),
                (_unique_name("number-a2"), owner_a_id),
                (_unique_name("number-ownerless"), None),
                (_unique_name("number-a3"), owner_a_id),
            ):
                document_id = connection.execute(
                    text(
                        "INSERT INTO documents (name, file_type, owner_id) "
                        "VALUES (:name, 'TXT', :owner_id) RETURNING id"
                    ),
                    {"name": name, "owner_id": owner_id},
                ).scalar_one()
                existing_documents.append((document_id, owner_id))

        _migrate(db_engine, command.upgrade, "head")

        with Session(db_engine) as session:
            migrated = {
                document.id: (document.owner_id, document.owner_document_number)
                for document in session.scalars(
                    select(DocumentModel).where(
                        DocumentModel.id.in_(
                            document_id for document_id, _ in existing_documents
                        )
                    )
                )
            }

        assert set(migrated) == {
            document_id for document_id, _ in existing_documents
        }
        assert migrated == {
            existing_documents[0][0]: (owner_a_id, 1),
            existing_documents[1][0]: (owner_b_id, 1),
            existing_documents[2][0]: (owner_a_id, 2),
            existing_documents[3][0]: (None, None),
            existing_documents[4][0]: (owner_a_id, 3),
        }
    finally:
        _migrate(db_engine, command.upgrade, "head")


def test_processing_migration_downgrade_refuses_to_drop_job_or_page_data(
    db_engine,
) -> None:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document = DocumentModel(
            name=_unique_name("stage8-downgrade"),
            file_type="PDF",
            storage_path=f"stage8-{uuid4().hex}.pdf",
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=0,
            storage_path=document.storage_path,
        )
        session.add(version)
        session.flush()
        job = ProcessingJobModel(version_id=version.id)
        page = ExtractedPageModel(
            version_id=version.id,
            page_number=1,
            extracted_text="Preserve me.",
            status="extracted",
        )
        session.add_all((job, page))
        session.commit()
        version_id = version.id
        job_id = job.id
        page_id = page.id

    with pytest.raises(RuntimeError, match="Cannot downgrade Stage 8"):
        _migrate(db_engine, command.downgrade, "0003_users_ownership")

    with db_engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
        )
    with Session(db_engine) as session:
        assert session.get(ProcessingJobModel, job_id) is not None
        assert session.get(ExtractedPageModel, page_id).extracted_text == "Preserve me."
        assert session.get(VersionModel, version_id) is not None


def test_retry_schedule_migration_downgrade_preserves_scheduled_retries(
    db_engine,
) -> None:
    _migrate(db_engine, command.downgrade, "0004_processing_jobs")
    _migrate(db_engine, command.upgrade, "head")
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        document = DocumentModel(
            name=_unique_name("stage8-retry-migration"),
            file_type="TXT",
            storage_path=f"stage8-{uuid4().hex}.txt",
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=0,
            storage_path=document.storage_path,
        )
        session.add(version)
        session.flush()
        job = ProcessingJobModel(
            version_id=version.id,
            next_attempt_at=datetime.now(timezone.utc) + timedelta(minutes=1),
        )
        session.add(job)
        session.commit()
        job_id = job.id

    with pytest.raises(RuntimeError, match="Cannot downgrade processing retry"):
        _migrate(db_engine, command.downgrade, "0004_processing_jobs")

    with db_engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            ScriptDirectory.from_config(Config("alembic.ini")).get_current_head()
        )
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.next_attempt_at is not None
        job.next_attempt_at = None
        session.commit()

    _migrate(db_engine, command.downgrade, "0004_processing_jobs")
    with db_engine.connect() as connection:
        assert connection.scalar(
            text(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'processing_jobs'
                      AND column_name = 'next_attempt_at'
                )
                """
            )
        ) is False
    _migrate(db_engine, command.upgrade, "head")


def test_streamlit_inspection_uses_test_postgresql(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    import document_agent.api.application as api
    import document_agent.api.client as api_client_module

    monkeypatch.setenv("DOCUMENT_LIBRARY_ENV", "test")
    incoming = tmp_path / "incoming"
    managed = tmp_path / "managed"
    incoming.mkdir()
    managed.mkdir()
    monkeypatch.setattr(api, "IMPORT_DIR", incoming)
    monkeypatch.setattr(api, "STORAGE_DIR", managed)

    with TestClient(api.app) as client:
        class InProcessAPIClient:
            uploaded_document_id: int | None = None
            uploaded_document_number: int | None = None
            inspected_document_ids: list[int] = []

            def __init__(self, access_token: str | None = None, **kwargs) -> None:
                self.access_token = access_token

            def _request(self, method: str, path: str, **kwargs):
                headers = {}
                if self.access_token:
                    headers["Authorization"] = f"Bearer {self.access_token}"
                response = client.request(
                    method,
                    path,
                    headers=headers,
                    **kwargs,
                )
                if not response.is_success:
                    raise RuntimeError(response.json()["detail"])
                return response.json() if response.content else None

            def register(self, username: str, password: str):
                return self._request(
                    "POST",
                    "/auth/register",
                    json={"username": username, "password": password},
                )

            def login(self, username: str, password: str):
                return self._request(
                    "POST",
                    "/auth/login",
                    json={"username": username, "password": password},
                )

            def current_account(self):
                return self._request("GET", "/auth/me")

            def logout(self):
                self._request("POST", "/auth/logout")

            def list_documents(self):
                return self._request("GET", "/documents")

            def inspect_document(self, document_id: int):
                type(self).inspected_document_ids.append(document_id)
                return self._request("GET", f"/documents/{document_id}")

            def processing_status(self, document_id: int):
                return self._request(
                    "GET",
                    f"/documents/{document_id}/processing-status",
                )

            def extracted_pages(
                self,
                document_id: int,
                *,
                limit: int = 50,
                offset: int = 0,
            ):
                return self._request(
                    "GET",
                    f"/documents/{document_id}/pages",
                    params={"limit": limit, "offset": offset},
                )

            def upload(self, filename: str, content: bytes):
                result = self._request(
                    "POST",
                    "/documents/upload",
                    files={"file": (filename, content, "text/plain")},
                )
                type(self).uploaded_document_id = result["document"]["id"]
                type(self).uploaded_document_number = result["document"][
                    "owner_document_number"
                ]
                return result

        name = f"{_unique_name('streamlit')}.txt"
        app_path = Path(__file__).resolve().parents[1] / "frontend" / "app.py"

        with patch.object(
            api_client_module,
            "DocumentAPIClient",
            InProcessAPIClient,
        ):
            app = AppTest.from_file(str(app_path), default_timeout=10).run()
            app.text_input[2].set_value("stage7-test-streamlit")
            app.text_input[3].set_value("Stage7 test password!")
            next(
                button for button in app.button if button.label == "Create account"
            ).click()
            app.run()
            app.sidebar.radio[0].set_value("Add Document")
            app.run()
            app.file_uploader[0].upload(
                name,
                b"Database-backed Streamlit preview",
                "text/plain",
            )
            next(
                button for button in app.button if button.label == "Add document"
            ).click()
            app.run()
            app.sidebar.radio[0].set_value("Inspect Document")
            app.run()
            assert InProcessAPIClient.uploaded_document_id is not None
            assert InProcessAPIClient.uploaded_document_number is not None
            app.number_input[0].set_value(
                InProcessAPIClient.uploaded_document_number
            )
            next(
                button
                for button in app.button
                if button.label == "Inspect document"
            ).click()
            app.run()

            assert app.subheader[0].value == name
            assert InProcessAPIClient.inspected_document_ids == [
                InProcessAPIClient.uploaded_document_id
            ]
            assert any(
                "Database-backed Streamlit preview" in item.value
                for item in app.text
            )
            assert not app.exception


def _create_worker_job(
    db_engine,
    *,
    storage_path: str,
) -> tuple[int, int, int]:
    with Session(db_engine) as session:
        owner = UserModel(
            username=f"stage7-test-{uuid4().hex}",
            password_hash="argon2id-test-hash",
        )
        session.add(owner)
        session.flush()
        extension = Path(storage_path).suffix.lower()
        file_type = {
            ".csv": "CSV",
            ".md": "MD",
            ".pdf": "PDF",
            ".txt": "TXT",
        }[extension]
        document = DocumentModel(
            name=_unique_name("worker"),
            file_type=file_type,
            storage_path=storage_path,
            owner_id=owner.id,
        )
        session.add(document)
        session.flush()
        version = VersionModel(
            document_id=document.id,
            version_number=1,
            file_size=0,
            storage_path=storage_path,
        )
        session.add(version)
        session.flush()
        job = ProcessingJobModel(version_id=version.id)
        session.add(job)
        session.commit()
        return job.id, version.id, owner.id


def test_worker_claim_increments_attempt_and_resolves_document_owner(db_engine) -> None:
    job_id, version_id, owner_id = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )

    claim = claim_pending_job(lease_duration=timedelta(minutes=2))

    assert claim is not None
    assert claim.job_id == job_id
    assert claim.version_id == version_id
    assert claim.owner_id == owner_id
    assert claim.attempt_count == 1
    assert claim.claim_token
    assert len(claim.claim_token) <= 64
    assert claim.claim_token not in repr(claim)
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "processing"
        assert job.attempt_count == 1
        assert job.claim_token == claim.claim_token
        assert job.lease_expires_at is not None


def test_worker_processes_valid_managed_text_file(
    db_engine,
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "managed"
    storage_dir.mkdir()
    filename = f"{uuid4().hex}.txt"
    source = storage_dir / filename
    source.write_text("Background worker extracted this.", encoding="utf-8")
    job_id, version_id, _ = _create_worker_job(db_engine, storage_path=filename)
    claim = claim_pending_job()
    assert claim is not None

    assert process_claimed_job(claim, storage_dir=storage_dir)

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        pages = session.scalars(
            select(ExtractedPageModel).where(
                ExtractedPageModel.version_id == version_id
            )
        ).all()
        assert job is not None
        assert job.status == "completed"
        assert len(pages) == 1
        assert pages[0].page_number == 1
        assert pages[0].status == "extracted"
        assert pages[0].extracted_text == "Background worker extracted this."


def test_slow_extraction_renews_lease_and_completes(
    db_engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.processing.worker as worker_module

    storage_dir = tmp_path / "managed"
    storage_dir.mkdir()
    filename = f"{uuid4().hex}.txt"
    (storage_dir / filename).write_text("slow extraction", encoding="utf-8")
    job_id, _, _ = _create_worker_job(db_engine, storage_path=filename)
    lease_duration = timedelta(seconds=3)
    claim = claim_pending_job(lease_duration=lease_duration)
    assert claim is not None
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        initial_expiry = job.lease_expires_at
        assert initial_expiry is not None

    renewed = Event()
    original_renew = worker_module.renew_job_lease

    renewed_expiry = []

    def renew_and_signal(*args, **kwargs):
        did_renew = original_renew(*args, **kwargs)
        if did_renew:
            with Session(db_engine) as session:
                job = session.get(ProcessingJobModel, job_id)
                assert job is not None
                assert job.lease_expires_at is not None
                renewed_expiry.append(job.lease_expires_at)
            renewed.set()
        return did_renew

    monkeypatch.setattr(worker_module, "renew_job_lease", renew_and_signal)

    def slow_extractor(path: Path, *, import_dir: Path):
        assert path == storage_dir / filename
        assert import_dir == storage_dir
        assert renewed.wait(timeout=6), "heartbeat did not renew the lease"
        return [PageExtractionResult(1, "Extracted.", "extracted")]

    assert process_claimed_job(
        claim,
        storage_dir=storage_dir,
        lease_duration=lease_duration,
        extractor=slow_extractor,
    )
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "completed"
        assert job.lease_expires_at is None
        assert job.completed_at is not None
    assert renewed_expiry
    assert renewed_expiry[0] > initial_expiry


def test_two_workers_claim_distinct_jobs_concurrently(db_engine) -> None:
    job_ids = {
        _create_worker_job(
            db_engine,
            storage_path=f"{uuid4().hex}.txt",
        )[0]
        for _ in range(2)
    }
    start_claiming = Barrier(2)

    def claim_after_barrier():
        start_claiming.wait(timeout=10)
        return claim_pending_job()

    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = list(workers.map(lambda _: claim_after_barrier(), range(2)))

    claimed_ids = {claim.job_id for claim in claims if claim is not None}
    assert len(claimed_ids) == 2
    assert claimed_ids == job_ids
    assert len({claim.claim_token for claim in claims if claim is not None}) == 2


def test_claim_skips_locked_job_then_claims_it_after_release(db_engine) -> None:
    job_ids = [
        _create_worker_job(
            db_engine,
            storage_path=f"{uuid4().hex}.txt",
        )[0]
        for _ in range(2)
    ]
    session_a = Session(db_engine)
    try:
        locked_job_id = session_a.scalar(
            select(ProcessingJobModel.id)
            .where(ProcessingJobModel.id.in_(job_ids))
            .order_by(ProcessingJobModel.created_at, ProcessingJobModel.id)
            .limit(1)
            .with_for_update()
        )
        assert locked_job_id is not None
        session_b_claim = claim_pending_job()
        assert session_b_claim is not None
        assert session_b_claim.job_id != locked_job_id
        assert session_b_claim.job_id in job_ids
    finally:
        session_a.rollback()
        session_a.close()

    released_claim = claim_pending_job()
    assert released_claim is not None
    assert released_claim.job_id == locked_job_id


def test_worker_renews_only_the_current_unexpired_claim(db_engine) -> None:
    job_id, _, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )
    claim = claim_pending_job()
    assert claim is not None

    assert renew_job_lease(claim, lease_duration=timedelta(minutes=10))
    assert recover_expired_jobs() == RecoveryResult()
    stale_claim = ClaimedJob(
        job_id=claim.job_id,
        version_id=claim.version_id,
        document_id=claim.document_id,
        owner_id=claim.owner_id,
        storage_path=claim.storage_path,
        claim_token="stale-claim-token",
        attempt_count=claim.attempt_count,
    )
    assert not renew_job_lease(stale_claim)

    expired_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.lease_expires_at = expired_at
        session.commit()
    assert not renew_job_lease(claim)


def test_worker_recovers_expired_jobs_and_enforces_attempt_limit(
    db_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "3")
    retry_job_id, _, _ = _create_worker_job(
        db_engine,
        storage_path=f"retry-{uuid4().hex}.txt",
    )
    exhausted_job_id, _, _ = _create_worker_job(
        db_engine,
        storage_path=f"exhausted-{uuid4().hex}.txt",
    )
    expired_at = datetime.now(timezone.utc) - timedelta(minutes=1)
    with Session(db_engine) as session:
        retry_job = session.get(ProcessingJobModel, retry_job_id)
        exhausted_job = session.get(ProcessingJobModel, exhausted_job_id)
        assert retry_job is not None
        assert exhausted_job is not None
        for job, attempts in ((retry_job, 1), (exhausted_job, 3)):
            job.status = "processing"
            job.attempt_count = attempts
            job.claim_token = secrets.token_urlsafe(24)
            job.lease_expires_at = expired_at
            job.started_at = expired_at - timedelta(minutes=1)
        session.commit()

    result = recover_expired_jobs()

    assert result == RecoveryResult(retried=1, failed=1)
    with Session(db_engine) as session:
        retry_job = session.get(ProcessingJobModel, retry_job_id)
        exhausted_job = session.get(ProcessingJobModel, exhausted_job_id)
        assert retry_job is not None
        assert exhausted_job is not None
        assert retry_job.status == "pending"
        assert retry_job.claim_token is None
        assert retry_job.lease_expires_at is None
        assert retry_job.next_attempt_at is not None
        assert session.scalar(
            select(ProcessingJobModel.next_attempt_at > func.now()).where(
                ProcessingJobModel.id == retry_job_id
            )
        )
        assert exhausted_job.status == "failed"
        assert exhausted_job.completed_at is not None
    assert claim_pending_job() is None
    with Session(db_engine) as session:
        retry_job = session.get(ProcessingJobModel, retry_job_id)
        assert retry_job is not None
        retry_job.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()
    retry_claim = claim_pending_job()
    assert retry_claim is not None
    assert retry_claim.job_id == retry_job_id
    assert retry_claim.attempt_count == 2
    with Session(db_engine) as session:
        retry_job = session.get(ProcessingJobModel, retry_job_id)
        assert retry_job is not None
        assert retry_job.next_attempt_at is None


def test_worker_upserts_page_results_and_completes_atomically(db_engine) -> None:
    job_id, version_id, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.pdf",
    )
    claim = claim_pending_job()
    assert claim is not None
    initial_pages = [
        PageExtractionResult(1, "Initial text.", "extracted"),
        PageExtractionResult(2, None, "unreadable", "Page could not be read."),
    ]
    with Session(db_engine) as session:
        assert persist_page_results(session, claim, initial_pages)
        session.commit()

    updated_pages = [
        PageExtractionResult(1, "Updated text.", "ocr_extracted"),
        PageExtractionResult(2, "Recovered page.", "ocr_extracted"),
    ]
    assert complete_job(claim, updated_pages)

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        pages = session.scalars(
            select(ExtractedPageModel)
            .where(ExtractedPageModel.version_id == version_id)
            .order_by(ExtractedPageModel.page_number)
        ).all()
        assert job is not None
        assert job.status == "completed"
        assert job.completed_at is not None
        assert job.claim_token is None
        assert len(pages) == 2
        assert [page.page_number for page in pages] == [1, 2]
        assert [page.extracted_text for page in pages] == [
            "Updated text.",
            "Recovered page.",
        ]
        assert [page.status for page in pages] == [
            "ocr_extracted",
            "ocr_extracted",
        ]


def test_worker_completes_job_when_some_pages_are_unreadable(
    db_engine,
    tmp_path: Path,
) -> None:
    storage_dir = tmp_path / "managed"
    storage_dir.mkdir()
    filename = f"{uuid4().hex}.txt"
    (storage_dir / filename).write_text("valid managed document", encoding="utf-8")
    job_id, version_id, _ = _create_worker_job(db_engine, storage_path=filename)
    claim = claim_pending_job()
    assert claim is not None

    def mixed_results(path: Path, *, import_dir: Path):
        assert path == storage_dir / filename
        assert import_dir == storage_dir
        return [
            PageExtractionResult(1, "Readable.", "extracted"),
            PageExtractionResult(2, None, "unreadable", "OCR returned no text."),
        ]

    assert process_claimed_job(
        claim,
        storage_dir=storage_dir,
        extractor=mixed_results,
    )

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        pages = session.scalars(
            select(ExtractedPageModel)
            .where(ExtractedPageModel.version_id == version_id)
            .order_by(ExtractedPageModel.page_number)
        ).all()
        assert job is not None
        assert job.status == "completed"
        assert [page.status for page in pages] == ["extracted", "unreadable"]


def test_stale_worker_cannot_overwrite_pages_after_recovery(db_engine) -> None:
    job_id, version_id, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )
    stale_claim = claim_pending_job()
    assert stale_claim is not None
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()

    assert recover_expired_jobs().retried == 1
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()
    current_claim = claim_pending_job()
    assert current_claim is not None
    assert current_claim.claim_token != stale_claim.claim_token

    assert not complete_job(
        stale_claim,
        [PageExtractionResult(1, "Stale result.", "extracted")],
    )
    assert complete_job(
        current_claim,
        [PageExtractionResult(1, "Current result.", "extracted")],
    )
    with Session(db_engine) as session:
        page = session.scalar(
            select(ExtractedPageModel).where(
                ExtractedPageModel.version_id == version_id,
                ExtractedPageModel.page_number == 1,
            )
        )
        job = session.get(ProcessingJobModel, job_id)
        assert page is not None
        assert page.extracted_text == "Current result."
        assert job is not None
        assert job.status == "completed"


def test_stale_worker_cannot_overwrite_newer_failure(
    db_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "3")
    job_id, _, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )
    stale_claim = claim_pending_job()
    assert stale_claim is not None
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()

    assert recover_expired_jobs().retried == 1
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()
    current_claim = claim_pending_job()
    assert current_claim is not None
    assert current_claim.claim_token != stale_claim.claim_token
    assert handle_processing_failure(current_claim, ValueError("new failure"))

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        current_error = job.error_summary
        current_retry_at = job.next_attempt_at
        assert job.status == "pending"
        assert current_error == "Processing failed (ValueError)."
        assert current_retry_at is not None

    assert not handle_processing_failure(stale_claim, RuntimeError("stale failure"))
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "pending"
        assert job.error_summary == current_error
        assert job.next_attempt_at == current_retry_at


def test_page_persistence_failure_does_not_complete_job(db_engine) -> None:
    job_id, version_id, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )
    claim = claim_pending_job()
    assert claim is not None

    with pytest.raises(SQLAlchemyError):
        complete_job(
            claim,
            [
                PageExtractionResult(1, "First duplicate.", "extracted"),
                PageExtractionResult(1, "Second duplicate.", "extracted"),
            ],
        )

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        pages = session.scalars(
            select(ExtractedPageModel).where(
                ExtractedPageModel.version_id == version_id
            )
        ).all()
        assert job is not None
        assert job.status == "processing"
        assert job.completed_at is None
        assert pages == []


def test_lease_expiry_during_page_persistence_rolls_back_results(
    db_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.processing.worker as worker_module

    job_id, version_id, _ = _create_worker_job(
        db_engine,
        storage_path=f"{uuid4().hex}.txt",
    )
    claim = claim_pending_job()
    assert claim is not None
    persist_pages = worker_module.persist_page_results

    def expire_after_persist(session, current_claim, pages):
        persisted = persist_pages(session, current_claim, pages)
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.flush()
        return persisted

    monkeypatch.setattr(worker_module, "persist_page_results", expire_after_persist)
    assert not complete_job(
        claim,
        [PageExtractionResult(1, "Should roll back.", "extracted")],
    )

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        pages = session.scalars(
            select(ExtractedPageModel).where(
                ExtractedPageModel.version_id == version_id
            )
        ).all()
        assert job is not None
        assert job.status == "processing"
        assert pages == []


def test_heartbeat_shutdown_is_bounded_when_database_call_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.processing.worker as worker_module

    claim = ClaimedJob(
        job_id=1,
        version_id=2,
        document_id=3,
        owner_id=4,
        storage_path=None,
        claim_token="claim-token",
        attempt_count=1,
    )
    started = Event()
    release = Event()
    finished = Event()
    monkeypatch.setattr(
        worker_module,
        "HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS",
        0.02,
    )

    def stalled_renewal(*args, **kwargs):
        started.set()
        release.wait(timeout=5)
        finished.set()
        return True

    monkeypatch.setattr(worker_module, "renew_job_lease", stalled_renewal)
    with worker_module._lease_heartbeat(claim, timedelta(seconds=3)) as claim_lost:
        assert started.wait(timeout=3)
        shutdown_started = time.monotonic()
    assert time.monotonic() - shutdown_started < 0.5
    assert claim_lost.is_set()
    release.set()
    assert finished.wait(timeout=2)


def test_worker_failure_retries_then_fails_without_exposing_error_text(
    db_engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "2")
    storage_dir = tmp_path / "managed"
    storage_dir.mkdir()
    filename = f"{uuid4().hex}.txt"
    (storage_dir / filename).write_text("document text", encoding="utf-8")
    job_id, _, _ = _create_worker_job(db_engine, storage_path=filename)

    def broken_extractor(path: Path, *, import_dir: Path):
        assert path == storage_dir / filename
        assert import_dir == storage_dir
        raise RuntimeError("sensitive extracted content")

    first_claim = claim_pending_job()
    assert first_claim is not None
    assert not process_claimed_job(
        first_claim,
        storage_dir=storage_dir,
        extractor=broken_extractor,
    )
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "pending"
        assert job.error_summary == "Processing failed (RuntimeError)."
        assert "sensitive extracted content" not in job.error_summary
        assert job.next_attempt_at is not None
        assert session.scalar(
            select(ProcessingJobModel.next_attempt_at > func.now()).where(
                ProcessingJobModel.id == job_id
            )
        )
    assert claim_pending_job() is None
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        job.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()

    second_claim = claim_pending_job()
    assert second_claim is not None
    assert second_claim.attempt_count == 2
    assert not process_claimed_job(
        second_claim,
        storage_dir=storage_dir,
        extractor=broken_extractor,
    )
    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.completed_at is not None


@pytest.mark.parametrize(
    ("storage_path", "failure_type"),
    [
        (f"missing-{uuid4().hex}.txt", "ManagedFileMissingError"),
        ("../outside-worker-file.txt", "UnsafeManagedPathError"),
        (f"linked-{uuid4().hex}.txt", "UnsafeManagedPathError"),
    ],
)
def test_worker_rejects_missing_traversal_and_symlink_paths(
    db_engine,
    tmp_path: Path,
    storage_path: str,
    failure_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "1")
    storage_dir = tmp_path / "managed"
    storage_dir.mkdir()
    outside_file = tmp_path / "outside-worker-file.txt"
    outside_file.write_text("must not be read", encoding="utf-8")
    if storage_path.startswith("linked-"):
        (storage_dir / storage_path).symlink_to(outside_file)
    job_id, _, _ = _create_worker_job(db_engine, storage_path=storage_path)
    claim = claim_pending_job()
    assert claim is not None

    assert not process_claimed_job(
        claim,
        storage_dir=storage_dir,
    )

    with Session(db_engine) as session:
        job = session.get(ProcessingJobModel, job_id)
        assert job is not None
        assert job.status == "failed"
        assert job.error_summary == f"Processing failed ({failure_type})."
        assert str(outside_file) not in job.error_summary


def test_worker_once_and_graceful_stop_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    import document_agent.processing.worker as worker_module

    claim = ClaimedJob(
        job_id=1,
        version_id=2,
        document_id=3,
        owner_id=4,
        storage_path="ignored.txt",
        claim_token="claim-token",
        attempt_count=1,
    )
    calls = {"claimed": 0, "processed": 0}

    def recover(**kwargs):
        assert not kwargs
        return RecoveryResult()

    monkeypatch.setattr(worker_module, "recover_expired_jobs", recover)

    def claim_once(**kwargs):
        assert kwargs["lease_duration"] > timedelta(0)
        calls["claimed"] += 1
        return claim

    def process_once(claimed_job, **kwargs):
        assert claimed_job is claim
        assert "lease_duration" in kwargs
        assert "max_attempts" not in kwargs
        calls["processed"] += 1
        return True

    monkeypatch.setattr(worker_module, "claim_pending_job", claim_once)
    monkeypatch.setattr(worker_module, "process_claimed_job", process_once)

    assert run_worker(once=True) == 1
    assert calls == {"claimed": 1, "processed": 1}

    stopping = Event()
    calls["claimed"] = 0

    def stop_after_processing(claimed_job, **kwargs):
        assert claimed_job is claim
        assert "max_attempts" not in kwargs
        stopping.set()
        return True

    monkeypatch.setattr(worker_module, "process_claimed_job", stop_after_processing)
    assert run_worker(stop_event=stopping, poll_interval=0.1) == 1
    assert calls["claimed"] == 1


def test_worker_cli_once_passes_limits_without_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.processing.worker as worker_module

    received_options: dict[str, object] = {}

    def run_with_options(**kwargs):
        received_options.update(kwargs)
        return 0

    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "2")
    monkeypatch.setattr(worker_module, "run_worker", run_with_options)
    worker_module.main(
        [
            "--once",
            "--poll-interval",
            "0.5",
            "--lease-seconds",
            "20",
        ]
    )

    assert received_options["once"] is True
    assert received_options["poll_interval"] == 0.5
    assert received_options["lease_duration"] == timedelta(seconds=20)
    assert "max_attempts" not in received_options
    assert "DOCUMENT_PROCESSING_MAX_ATTEMPTS" in (
        worker_module.build_parser().format_help()
    )


def test_worker_rejects_short_leases_and_invalid_shared_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.processing.worker as worker_module

    with pytest.raises(ValueError, match="at least 3 seconds"):
        claim_pending_job(lease_duration=timedelta(seconds=2))
    with pytest.raises(ValueError, match="at least 3 seconds"):
        run_worker(lease_duration=timedelta(seconds=2))

    monkeypatch.setenv("DOCUMENT_PROCESSING_MAX_ATTEMPTS", "0")
    with pytest.raises(ValueError, match="must be a positive integer"):
        worker_module.configured_max_attempts()
    with pytest.raises(SystemExit):
        worker_module.main(["--lease-seconds", "2"])


def _phase3_version(db_engine, *, owner_id=None, document_id=None, pages=()):
    from document_agent.processing.document_profile import DocumentProfileRequest

    with Session(db_engine) as session:
        if owner_id is None:
            owner = UserModel(username=f"stage7-test-{uuid4().hex}", password_hash="synthetic")
            session.add(owner)
            session.flush()
            owner_id = owner.id
        if document_id is None:
            document = DocumentModel(name=_unique_name("intelligence"), file_type="TXT", owner_id=owner_id)
            session.add(document)
            session.flush()
            document_id = document.id
        last_number = session.scalar(
            select(func.max(VersionModel.version_number)).where(VersionModel.document_id == document_id)
        )
        version = VersionModel(document_id=document_id, version_number=(last_number or 0) + 1)
        session.add(version)
        session.flush()
        request = DocumentProfileRequest(owner_id=owner_id, document_id=document_id, version_id=version.id)
        for number, (status, extracted_text) in enumerate(pages, start=1):
            session.add(ExtractedPageModel(
                version_id=version.id, page_number=number, status=status, extracted_text=extracted_text,
            ))
        session.commit()
    return request


def test_verified_knowledge_is_idempotent_owner_version_and_source_scoped(db_engine) -> None:
    from document_agent.processing.document_profile import SourceEvidence
    from document_agent.processing.dynamic_extraction import record_identity
    from document_agent.processing.query_understanding import RequestedField
    from document_agent.processing.research_plan import AuthorizedScope, SelectedVersion
    from document_agent.processing.research_result import ResearchCell, ResearchRecord, ResearchTarget, SourcedValue
    from document_agent.processing.research_tools import ResearchTools
    from document_agent.processing.retrieval import CatalogueRestrictions
    from document_agent.processing.structured_operations import normalize_value

    line = "Item X | Amount: USD 0.10. Also called reported value."
    request = _phase3_version(db_engine, pages=(("extracted", line),))
    scope = AuthorizedScope(owner_id=request.owner_id, kind="selected", restrictions=CatalogueRestrictions(),
                            targets=(SelectedVersion(document_id=request.document_id, version_id=request.version_id),))
    tools = ResearchTools(scope, time.monotonic() + 15)
    target = ResearchTarget(document_id=request.document_id, version_id=request.version_id, name="Synthetic.txt")
    stamp = tools.stamps((target,))[(request.document_id, request.version_id)]
    evidence = SourceEvidence(document_id=request.document_id, version_id=request.version_id,
                              page_number=1, quote=line, start_offset=0, end_offset=len(line))
    field = RequestedField(name="amount", description="Source amount also called reported value",
                           value_type="decimal", unit="USD")
    record = ResearchRecord(record_id=record_identity(evidence, scalar=True), document_id=request.document_id,
                            version_id=request.version_id, anchor=evidence, cells=(ResearchCell(
                                field="amount", status="found", candidates=(SourcedValue(
                                    raw="USD 0.10", normalized=normalize_value("USD 0.10", field),
                                    evidence=evidence,
                                ),),
                            ),))
    for _ in range(2):
        assert tools.publish_knowledge(target, stamp, (field,), (record,),
                                       grain="reported_per_version", coverage_complete=True) == 1
    with Session(db_engine) as session:
        assert session.scalar(select(func.count()).select_from(VerifiedKnowledgeModel).where(
            VerifiedKnowledgeModel.version_id == request.version_id,
        )) == 1
    equivalent = RequestedField(name="reported value", description=field.description,
                                value_type="decimal", unit="USD")
    saved = tools.knowledge(target, stamp, (equivalent,), grain="reported_per_version")
    assert saved.complete and saved.records[0].cells[0].field == "reported value"

    other_version = _phase3_version(db_engine, owner_id=request.owner_id, document_id=request.document_id,
                                    pages=(("extracted", line),))
    other_target = ResearchTarget(document_id=request.document_id, version_id=other_version.version_id,
                                  name="Other version.txt")
    other_scope = scope.model_copy(update={"targets": (
        SelectedVersion(document_id=request.document_id, version_id=other_version.version_id),
    )})
    other_tools = ResearchTools(other_scope, time.monotonic() + 15)
    other_stamp = other_tools.stamps((other_target,))[(request.document_id, other_version.version_id)]
    assert other_tools.knowledge(other_target, other_stamp, (equivalent,), grain="reported_per_version").records == ()

    with Session(db_engine) as session:
        session.query(ExtractedPageModel).filter_by(version_id=request.version_id).update(
            {"extracted_text": "Item X | Amount: USD 0.20."}, synchronize_session=False,
        )
        session.commit()
    changed_stamp = tools.stamps((target,))[(request.document_id, request.version_id)]
    assert changed_stamp != stamp
    assert tools.knowledge(target, changed_stamp, (field,), grain="reported_per_version").records == ()

    foreign_scope = scope.model_copy(update={"owner_id": request.owner_id + 1})
    foreign_tools = ResearchTools(foreign_scope, time.monotonic() + 15)
    assert foreign_tools.knowledge(target, stamp, (field,), grain="reported_per_version").records == ()


def _phase3_mock_model(monkeypatch, *, title="Compressor inventory", summary="Lists stock and suppliers."):
    from document_agent.processing import llm_client

    def request_model(model, *, data, **kwargs):
        page = data["pages"][0]
        quote = page["text"]
        facts = []
        if "AX-7/04" in quote:
            facts.append({
                "label": "Part reference", "value": "AX-7/04",
                "evidence": {"page_number": page["page_number"], "quote": quote},
            })
        return model.model_validate_json(json.dumps({
            "status": "identified", "category": "Manufacturing", "document_type": "Stock inventory",
            "title": title, "purpose": "Report stock.", "context": "Warehouse receiving.",
            "summary": summary, "languages": ["English"], "topics": ["Materials"],
            "entities": [{"name": "Acme", "kind": "Supplier"}],
            "available_information": ["Part references"], "sections": [
                {"title": "Parts", "start_page": page["page_number"], "end_page": page["page_number"]},
            ],
            "key_facts": facts,
            "supporting_quotes": [{"page_number": page["page_number"], "quote": quote}],
        }))

    monkeypatch.setattr(llm_client, "request_model", request_model)


def test_phase3_publication_index_scope_refresh_and_version_history(db_engine, monkeypatch):
    from document_agent.db.intelligence_repository import (
        claim_intelligence_job, get_version_intelligence, schedule_intelligence_backfill,
    )
    from document_agent.processing.intelligence_worker import process_intelligence_job
    from document_agent.processing.retrieval import ContextualSearch, search_contextual_documents

    source = "Stock reference AX-7/04."
    first = _phase3_version(db_engine, pages=(("extracted", source), ("unreadable", None)))
    second = _phase3_version(db_engine, owner_id=first.owner_id, pages=(("extracted", "Notes."),))
    outsider = _phase3_version(db_engine, pages=(("extracted", source),))
    assert schedule_intelligence_backfill(owner_id=first.owner_id, dry_run=False).scheduled == 2
    lease = timedelta(seconds=30)
    _phase3_mock_model(monkeypatch)
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert claim.request == first
    assert process_intelligence_job(claim, lease_duration=lease, max_attempts=3)
    state = get_version_intelligence(first)
    assert state.status == "completed" and state.freshness == "current"
    assert state.profile.coverage.status == "partial"
    assert state.profile.key_facts[0].evidence.quote == source
    assert state.profile.key_facts[0].evidence.version_id == first.version_id
    assert get_version_intelligence(first.model_copy(update={"owner_id": outsider.owner_id})) is None

    _phase3_mock_model(monkeypatch, title="Warehouse notes", summary="The compressor is stocked here.")
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert claim.request == second
    assert process_intelligence_job(claim, lease_duration=lease, max_attempts=3)
    exact = ContextualSearch(
        category="manufacturing", document_type="Stock Inventory", entity="ACME",
        topic="Materials", available_information="Part references", exact_value="ax-7/04",
    )
    matches = search_contextual_documents(exact, owner_id=first.owner_id)
    assert [(item.version_id, item.coverage_status) for item in matches] == [(first.version_id, "partial")]
    assert not search_contextual_documents(exact, owner_id=outsider.owner_id)
    assert not search_contextual_documents(
        exact.model_copy(update={"exact_value": "AX 7 04"}), owner_id=first.owner_id
    )
    ranked = search_contextual_documents(
        ContextualSearch(query="compressor", document_ids=(first.document_id, second.document_id)),
        owner_id=first.owner_id,
    )
    assert [match.version_id for match in ranked] == [first.version_id, second.version_id]
    assert ranked[0].score > ranked[1].score
    assert search_contextual_documents(
        ContextualSearch(query="compressor", offset=1, limit=1), owner_id=first.owner_id
    ) == ranked[1:]

    latest = _phase3_version(
        db_engine, owner_id=first.owner_id, document_id=first.document_id,
    )
    assert get_version_intelligence(latest).requires_extraction
    assert not search_contextual_documents(exact, owner_id=first.owner_id)
    assert search_contextual_documents(
        exact.model_copy(update={"version_ids": (first.version_id,)}), owner_id=first.owner_id,
    )[0].version_id == first.version_id

    with Session(db_engine) as session:
        page = session.scalar(select(ExtractedPageModel).where(
            ExtractedPageModel.version_id == first.version_id, ExtractedPageModel.page_number == 1,
        ))
        page.extracted_text = "Replacement text."
        session.commit()
    assert get_version_intelligence(first).status == "stale"
    assert not search_contextual_documents(
        exact.model_copy(update={"version_ids": (first.version_id,)}), owner_id=first.owner_id,
    )
    _phase3_mock_model(monkeypatch, title="Replacement inventory", summary="Replacement search wording.")
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert claim.request == first
    assert process_intelligence_job(claim, lease_duration=lease, max_attempts=3)
    refreshed = get_version_intelligence(first)
    assert refreshed.profile.source_fingerprint != state.profile.source_fingerprint
    assert search_contextual_documents(
        ContextualSearch(query="replacement", version_ids=(first.version_id,)), owner_id=first.owner_id,
    )[0].title == "Replacement inventory"


def test_phase3_extraction_scheduling_and_blank_pages(db_engine, monkeypatch):
    from document_agent.db.db_models import DocumentIntelligenceModel
    from document_agent.db.intelligence_repository import claim_intelligence_job, get_version_intelligence
    from document_agent.processing import llm_client
    from document_agent.processing.document_profile import DocumentProfileRequest
    from document_agent.processing.intelligence_worker import process_intelligence_job

    _, version_id, _ = _create_worker_job(db_engine, storage_path="synthetic.txt")
    extraction = claim_pending_job()
    assert extraction.version_id == version_id
    assert complete_job(extraction, [PageExtractionResult(1, "Canonical text.", "extracted")])
    lease = timedelta(seconds=30)
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert claim.request.version_id == version_id

    def configuration_missing(*args, **kwargs):
        raise llm_client.LLMConfigurationError("private provider detail")

    monkeypatch.setattr(llm_client, "request_model", configuration_missing)
    assert not process_intelligence_job(claim, lease_duration=lease, max_attempts=3)
    assert get_version_intelligence(claim.request).failure_reason == "configuration"
    with Session(db_engine) as session:
        assert session.get(ProcessingJobModel, extraction.job_id).status == "completed"
        assert session.scalar(select(ExtractedPageModel.extracted_text).where(
            ExtractedPageModel.version_id == version_id,
        )) == "Canonical text."
    _, blank_version, blank_owner = _create_worker_job(db_engine, storage_path="blank.txt")
    extraction = claim_pending_job()
    assert extraction.version_id == blank_version
    assert complete_job(extraction, [PageExtractionResult(1, "\u3000\t", "extracted")])
    request = DocumentProfileRequest(
        document_id=extraction.document_id, owner_id=blank_owner, version_id=blank_version,
    )
    assert get_version_intelligence(request).status == "no_usable_content"
    assert claim_intelligence_job(lease_duration=lease, max_attempts=3) is None
    with Session(db_engine) as session:
        status = session.get(DocumentIntelligenceModel, blank_version)
        assert status.attempt_count == 0 and status.profile is None


def test_phase3_backfill_migration_preserves_data_and_is_resumable(db_engine):
    from document_agent.db.db_models import DocumentIntelligenceModel
    from document_agent.db.intelligence_repository import schedule_intelligence_backfill

    _migrate(db_engine, command.downgrade, "0006_owner_document_numbers")
    try:
        first = _phase3_version(db_engine, pages=(("ocr_extracted", "Harbor schedule"),))
        second = _phase3_version(db_engine, owner_id=first.owner_id)
        third = _phase3_version(db_engine, owner_id=first.owner_id, pages=(("unreadable", None),))
        outsider = _phase3_version(db_engine, pages=(("extracted", "Do not schedule"),))
    finally:
        _migrate(db_engine, command.upgrade, "head")
    preview = schedule_intelligence_backfill(owner_id=first.owner_id, limit=1)
    assert (preview.eligible, preview.scheduled, preview.next_after_version_id) == (1, 0, first.version_id)
    with Session(db_engine) as session:
        assert session.get(DocumentIntelligenceModel, first.version_id) is None
    fill = schedule_intelligence_backfill(owner_id=first.owner_id, limit=1, dry_run=False)
    assert (fill.eligible, fill.scheduled) == (1, 1)
    assert schedule_intelligence_backfill(owner_id=first.owner_id, limit=1).already_queued == 1
    rest = schedule_intelligence_backfill(
        owner_id=first.owner_id, after_version_id=fill.next_after_version_id, dry_run=False,
    )
    assert (rest.examined, rest.no_usable_content, rest.requires_extraction) == (2, 1, 1)
    with Session(db_engine) as session:
        scheduled = session.get(DocumentIntelligenceModel, first.version_id)
        assert scheduled.owner_id == first.owner_id and scheduled.status == "pending"
        assert session.get(DocumentIntelligenceModel, second.version_id) is None
        assert session.get(DocumentIntelligenceModel, third.version_id).status == "no_usable_content"
        assert session.get(DocumentIntelligenceModel, outsider.version_id) is None
        assert session.scalar(select(ExtractedPageModel.extracted_text).where(
            ExtractedPageModel.version_id == first.version_id,
        )) == "Harbor schedule"
    _migrate(db_engine, command.downgrade, "0006_owner_document_numbers")
    try:
        with Session(db_engine) as session:
            assert session.get(VersionModel, first.version_id) is not None
            assert session.scalar(select(ExtractedPageModel.extracted_text).where(
                ExtractedPageModel.version_id == first.version_id,
            )) == "Harbor schedule"
    finally:
        _migrate(db_engine, command.upgrade, "head")


def test_phase3_claim_races_recovery_and_ownership_change(db_engine, monkeypatch):
    from document_agent.db.db_models import DocumentIntelligenceModel
    from document_agent.db.intelligence_repository import (
        claim_intelligence_job, fail_intelligence_job, get_version_intelligence,
        publish_intelligence, recover_intelligence_jobs, schedule_intelligence_backfill,
    )
    from document_agent.processing.document_understanding import understand_document

    request = _phase3_version(db_engine, pages=(("extracted", "Stock reference AX-7/04."),))
    other = _phase3_version(db_engine)
    schedule_intelligence_backfill(owner_id=request.owner_id, dry_run=False)
    lease = timedelta(seconds=30)
    barrier = Barrier(2)

    def claim_at_barrier():
        barrier.wait(timeout=5)
        return claim_intelligence_job(lease_duration=lease, max_attempts=3)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = [executor.submit(claim_at_barrier) for _ in range(2)]
        claims = [future.result(timeout=10) for future in results]
    assert sum(claim is not None for claim in claims) == 1
    old = next(claim for claim in claims if claim is not None)
    assert old.request == request
    _phase3_mock_model(monkeypatch)
    profile = understand_document(request)

    with Session(db_engine) as session:
        job = session.get(DocumentIntelligenceModel, request.version_id)
        job.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        session.commit()
    assert recover_intelligence_jobs(max_attempts=3) == (1, 0)
    assert claim_intelligence_job(lease_duration=lease, max_attempts=3) is None
    with Session(db_engine) as session:
        job = session.get(DocumentIntelligenceModel, request.version_id)
        job.next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.commit()
    retry = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert retry.attempt == 2 and retry.token != old.token
    assert publish_intelligence(old, profile) == "claim_lost"
    assert fail_intelligence_job(retry, reason="timeout", retryable=True, max_attempts=2)
    assert get_version_intelligence(request).status == "failed"
    assert schedule_intelligence_backfill(owner_id=request.owner_id).skipped == 1
    assert schedule_intelligence_backfill(
        owner_id=request.owner_id, retry_failed=True, dry_run=False,
    ).scheduled == 1
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert publish_intelligence(claim, profile) == "published"

    with Session(db_engine) as session:
        session.get(DocumentModel, request.document_id).owner_id = other.owner_id
        session.commit()
    assert get_version_intelligence(request) is None
    new_request = request.model_copy(update={"owner_id": other.owner_id})
    assert get_version_intelligence(new_request).status == "not_scheduled"
    assert get_version_intelligence(new_request).profile is None


def test_phase3_source_and_producer_changes_reject_outdated_intelligence(db_engine, monkeypatch):
    from document_agent.db.db_models import DocumentIntelligenceModel
    from document_agent.db.intelligence_repository import (
        claim_intelligence_job, get_version_intelligence, publish_intelligence,
        schedule_intelligence_backfill,
    )
    from document_agent.processing.document_understanding import understand_document
    from document_agent.processing.retrieval import ContextualSearch, search_contextual_documents

    request = _phase3_version(db_engine, pages=(("extracted", "Stock reference AX-7/04."),))
    schedule_intelligence_backfill(owner_id=request.owner_id, dry_run=False)
    lease = timedelta(seconds=30)
    old = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    _phase3_mock_model(monkeypatch)
    previous_profile = understand_document(request)
    with Session(db_engine) as session:
        page = session.scalar(select(ExtractedPageModel).where(
            ExtractedPageModel.version_id == request.version_id,
        ))
        page.extracted_text = "Source changed while profiling."
        session.commit()
    assert publish_intelligence(old, previous_profile) == "claim_lost"
    current = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert publish_intelligence(current, previous_profile) == "source_changed"
    assert publish_intelligence(current, understand_document(request)) == "published"
    with Session(db_engine) as session:
        state = session.get(DocumentIntelligenceModel, request.version_id)
        state.producer_revision = "retired/1"
        session.commit()
    assert get_version_intelligence(request).freshness == "stale"
    assert not search_contextual_documents(ContextualSearch(), owner_id=request.owner_id)
    report = schedule_intelligence_backfill(owner_id=request.owner_id, dry_run=False)
    assert (report.eligible, report.scheduled) == (1, 1)
    with Session(db_engine) as session:
        job = session.get(DocumentIntelligenceModel, request.version_id)
        assert job.status == "pending" and job.attempt_count == 0 and job.profile is None


def test_research_selection_resolves_owned_pins_latest_versions_and_catalogue_restrictions(db_engine):
    from document_agent.db.postgres_catalogue import OwnedResearchVersion, resolve_owned_research_versions

    original = _phase3_version(db_engine)
    newer = _phase3_version(
        db_engine, owner_id=original.owner_id, document_id=original.document_id,
    )
    sibling = _phase3_version(db_engine, owner_id=original.owner_id)
    outsider = _phase3_version(db_engine)
    with Session(db_engine) as session:
        collection = CollectionModel(name=_unique_name("research"))
        session.add(collection)
        session.flush()
        session.get(DocumentModel, original.document_id).collection_id = collection.id
        session.get(DocumentModel, sibling.document_id).status = "archived"
        versionless = DocumentModel(
            name=_unique_name("versionless"), owner_id=original.owner_id, file_type="TXT",
        )
        session.add(versionless)
        session.flush()
        collection_id = collection.id
        versionless_id = versionless.id
        session.commit()

    selected = (original.document_id, sibling.document_id, outsider.document_id, versionless_id)
    assert resolve_owned_research_versions(owner_id=original.owner_id, document_ids=selected) == (
        OwnedResearchVersion(original.document_id, newer.version_id),
        OwnedResearchVersion(sibling.document_id, sibling.version_id),
        OwnedResearchVersion(versionless_id, None),
    )
    assert resolve_owned_research_versions(
        owner_id=original.owner_id, document_ids=selected, collection_id=collection_id,
        exclude_archived=True, file_types=("TXT",),
        pinned_versions=((original.document_id, original.version_id),),
    ) == (OwnedResearchVersion(original.document_id, original.version_id),)
    assert resolve_owned_research_versions(
        owner_id=original.owner_id, document_ids=(original.document_id,),
        pinned_versions=((original.document_id, sibling.version_id),),
    ) == (OwnedResearchVersion(original.document_id, None),)


def test_research_manifest_exact_page_windows_and_source_revision(db_engine):
    from document_agent.processing.research_plan import AuthorizedScope, SelectedVersion
    from document_agent.processing.research_tools import ResearchTools, target_key
    from document_agent.processing.retrieval import CatalogueRestrictions

    old = _phase3_version(db_engine, pages=(("extracted", "ABCDéFGHIJ"), ("unreadable", None)))
    newer = _phase3_version(
        db_engine, owner_id=old.owner_id, document_id=old.document_id,
        pages=(("extracted", "Newer text."),),
    )
    outsider = _phase3_version(db_engine, pages=(("extracted", "Other owner."),))
    selected = (SelectedVersion(document_id=old.document_id, version_id=old.version_id),)
    scope = AuthorizedScope(
        owner_id=old.owner_id, kind="selected", targets=selected,
        restrictions=CatalogueRestrictions(file_types=("TXT",)),
    )
    tools = ResearchTools(scope, time.monotonic() + 30)
    ceilings = tools.ceilings()
    seal = tools.seal(ceilings, selected)
    assert (seal.documents, seal.entries, seal.versions) == (1, 1, 1)
    target, = tools.manifest_page(seal, selected, limit=1)
    assert target.version_id == old.version_id and target.version_id != newer.version_id
    assert tools.manifest_page(seal, selected, after=target_key(target), limit=1) == ()
    window, unreadable = tools.pages(target, page=1, offset=4, characters=3, limit=2)
    assert (window.start, window.text, window.before, window.after) == (4, "éFG", "CD", "HI")
    assert unreadable.page == 2 and unreadable.status == "unreadable"
    stamps = tools.stamps((target,))
    with Session(db_engine) as session:
        page = session.scalar(select(ExtractedPageModel).where(
            ExtractedPageModel.version_id == old.version_id, ExtractedPageModel.page_number == 1,
        ))
        page.extracted_text = "Changed."
        session.commit()
    assert tools.stamps((target,)) != stamps
    assert tools.seal(ceilings, selected) == seal

    library_tools = ResearchTools(AuthorizedScope(
        owner_id=old.owner_id, kind="library", targets=(), restrictions=CatalogueRestrictions(),
    ), time.monotonic() + 30)
    assert not library_tools.stamps((
        SelectedVersion(document_id=outsider.document_id, version_id=outsider.version_id),
    ))
    current_seal = library_tools.seal(library_tools.ceilings(), None)
    current, = library_tools.manifest_page(current_seal, None, limit=1)
    assert current.version_id == newer.version_id


def test_answer_pipeline_rechecks_database_canonical_evidence_and_revision(db_engine, monkeypatch):
    from document_agent.auth import AuthenticatedPrincipal
    from document_agent.processing import llm_client
    from document_agent.processing.answer_intelligence import answer_question, generate_research_answer
    from document_agent.processing.research_plan import ResearchQueryRequest

    text = "Pump P-4 | Amount: USD 42.10."
    source = _phase3_version(db_engine, pages=(("extracted", text),))
    principal = AuthenticatedPrincipal(user=UserModel(id=source.owner_id), session=UserSessionModel())

    def provider(model, **kwargs):
        if kwargs["schema_name"] == "query_understanding":
            payload = {
                "goals": ["fact_retrieval"],
                "requested_fields": [{
                    "name": "Amount", "description": "The reported amount.", "value_type": "decimal",
                    "unit": "USD",
                }],
                "entities": [], "document_type_hints": [], "category_hints": [],
                "document_references": [], "document_requirements": [], "search_terms": ["amount"],
                "filters": [], "temporal_constraints": [], "aggregations": [], "comparison": None,
                "group_by": [], "sort_by": [], "record_subject": None,
                "record_grain": "reported_per_version", "coverage": "targeted",
                "output_format": "table", "requested_limit": None, "ambiguities": [],
            }
        else:
            assert kwargs["schema_name"] == "research_extraction"
            anchor = {"source_id": 1, "quote": text, "occurrence": None}
            payload = {"records": [{
                "anchor": anchor, "boundary_uncertain": False, "cells": [{
                    "field_id": 1, "status": "found", "values": [{
                        "raw": "USD 42.10", **anchor,
                    }],
                }],
            }], "membership": [], "more_records": False}
        return model.model_validate_json(json.dumps(payload))

    monkeypatch.setattr(llm_client, "request_model", provider)
    outcome = answer_question(ResearchQueryRequest(
        question="What is the reported amount?", document_ids=(source.document_id,),
    ), principal=principal)
    assert outcome.answer.status == "complete" and outcome.answer.provider_calls == 0
    citation, = outcome.answer.citations
    assert citation.version_id == source.version_id
    assert citation.page_number == 1 and citation.quote == text
    assert outcome.answer.records[0].cells[0].candidates[0].normalized.value == "42.10"

    with Session(db_engine) as session:
        page = session.scalar(select(ExtractedPageModel).where(
            ExtractedPageModel.version_id == source.version_id,
        ))
        page.extracted_text = "Pump P-4 | Amount: USD 99.00."
        session.commit()
    stale = generate_research_answer(outcome.plan, outcome.research_result, principal=principal)
    assert stale.status == "unavailable" and stale.error.code == "source_changed"
    assert stale.citations == stale.records == ()


def test_research_api_reads_profile_and_historical_page_with_real_owner_scope(db_engine, monkeypatch):
    from document_agent.api import app
    from document_agent.api.research_runs import ResearchCoordinator
    from document_agent.db.intelligence_repository import (
        claim_intelligence_job, get_version_intelligence, schedule_intelligence_backfill,
    )
    from document_agent.processing import llm_client
    from document_agent.processing.intelligence_worker import process_intelligence_job

    text = "🚀 Stock reference AX-7/04."
    historical = _phase3_version(db_engine, pages=(("extracted", text),))
    latest = _phase3_version(db_engine, owner_id=historical.owner_id, document_id=historical.document_id,
                             pages=(("extracted", "Current stock reference ZX-8."),))
    outsider = _phase3_version(db_engine, pages=(("extracted", "Another owner's stock."),))

    def login_headers(owner_id):
        token = secrets.token_urlsafe(32)
        with Session(db_engine) as session:
            session.add(UserSessionModel(
                user_id=owner_id, token_hash=hashlib.sha256(token.encode()).hexdigest(),
                expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
            ))
            session.commit()
        return {"Authorization": f"Bearer {token}"}

    owner_headers, other_headers = login_headers(historical.owner_id), login_headers(outsider.owner_id)
    _phase3_mock_model(monkeypatch)
    schedule_intelligence_backfill(owner_id=historical.owner_id, limit=1, dry_run=False)
    lease = timedelta(seconds=30)
    claim = claim_intelligence_job(lease_duration=lease, max_attempts=3)
    assert claim.request == historical
    assert process_intelligence_job(claim, lease_duration=lease, max_attempts=3)
    assert get_version_intelligence(historical).profile.coverage.status == "complete"

    calls = []

    def model_response(model, **kwargs):
        task = kwargs["schema_name"]
        calls.append(task)
        if task == "answer_associations":
            data = kwargs["data"]
            item, = data["items"]
            assert item["association"] == "Part reference"
            assert item["literal_or_verdict"] == "AX-7/04"
            assert data["quotes"][item["quote"]] == text
            return model.model_validate({
                "items": ({"reference": item["reference"], "verdict": "supported", "shared_literal": None},),
            })
        assert task == "query_understanding"
        return model.model_validate_json(json.dumps({
            "goals": ["fact_retrieval"], "record_subject": None,
            "requested_fields": [{"name": "Part reference", "description": "The reported part reference.",
                                  "value_type": "identifier", "unit": None}],
            "entities": [], "document_type_hints": [], "category_hints": [], "document_references": [],
            "document_requirements": [], "search_terms": ["part reference"], "filters": [],
            "temporal_constraints": [], "aggregations": [], "comparison": None, "group_by": [],
            "sort_by": [], "record_grain": "reported_per_version", "coverage": "targeted",
            "output_format": "table", "requested_limit": None, "ambiguities": [],
        }))

    monkeypatch.setattr(llm_client, "request_model", model_response)
    with TestClient(app) as client:
        submit = client.post("/documents/research", headers=owner_headers, json={
            "question": "What part reference is reported?",
            "pinned_versions": [{"document_id": historical.document_id, "version_id": historical.version_id}],
        })
        assert submit.status_code == 202, submit.text
        path = submit.headers["Location"]
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            status = client.get(path, headers=owner_headers).json()
            if status["state"] not in {"queued", "running"}:
                break
            time.sleep(0.02)
        assert status["state"] == "completed", status
        result = client.get(f"{path}/results", headers=owner_headers)
        assert result.status_code == 200, result.text
        payload = result.json()
        assert status["answer_status"] == payload["status"] == "complete"
        record, = payload["records"]
        assert record["version_id"] == historical.version_id
        cell, = record["cells"]
        value, = cell["candidates"]
        assert cell["status"] == "found"
        assert value["normalized"] == {"kind": "identifier", "value": "AX-7/04", "unit": None}
        citation, = payload["citations"]
        assert citation["version_id"] == historical.version_id and citation["quote"] == text
        assert calls == ["query_understanding", "answer_associations"]
        evidence = f"{path}/citations/{citation['evidence_id']}"
        assert client.get(evidence, headers=owner_headers).json()["text"] == text
        assert client.get(evidence, headers=other_headers).status_code == 404
        pages = f"/documents/{historical.document_id}/versions"
        assert client.get(f"{pages}/{latest.version_id}/pages/1", headers=owner_headers).json()["text"].endswith("ZX-8.")
        assert client.get(f"{pages}/{historical.version_id}/pages/1", headers=other_headers).status_code == 404
        assert client.get(f"{pages}/{outsider.version_id}/pages/1", headers=owner_headers).status_code == 404

        previous_coordinator = app.state.research_coordinator
        previous_coordinator.close()
        app.state.research_coordinator = ResearchCoordinator(durable=True)
        recovered = client.get(path, headers=owner_headers).json()
        assert recovered["state"] == "completed" and recovered["pages_available"] == 1
        recovered_result = client.get(f"{path}/results", headers=owner_headers)
        assert recovered_result.status_code == 200
        assert recovered_result.json()["citations"] == payload["citations"]
        assert client.get(evidence, headers=owner_headers).status_code == 200

        with Session(db_engine) as session:
            page = session.scalar(select(ExtractedPageModel).where(ExtractedPageModel.version_id == historical.version_id))
            page.extracted_text = "The previously cited content was changed."
            session.commit()
        assert client.get(evidence, headers=owner_headers).status_code == 409
