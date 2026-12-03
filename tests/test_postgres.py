"""PostgreSQL integration tests isolated to document_library_test."""

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import delete, or_, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session
from unittest.mock import patch

from document_agent.catalogue import (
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
from document_agent.database import (
    DatabaseConfigurationError,
    get_engine,
)
from document_agent.db_models import (
    CollectionModel,
    DocumentModel,
    UserModel,
    UserSessionModel,
    VersionModel,
)
from document_agent.json_migration import JSONMigrationError, migrate_json_catalogue
from document_agent.importer import import_file
from document_agent.postgres_catalogue import (
    PostgresCatalogueError,
    insert_document as insert_postgres_document,
    storage_path_is_referenced,
)
from document_agent.psycopg_examples import (
    check_connection,
    demonstrate_rollback,
    find_document,
    find_document_by_name,
    insert_document as psycopg_insert_document,
    list_document_names,
    update_document_name as psycopg_update_document_name,
)
from document_agent.sqlalchemy_examples import (
    demonstrate_orm_rollback,
    insert_document as orm_insert_document,
    lookup_document,
    update_document_name as orm_update_document_name,
)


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
    import document_agent.postgres_catalogue as postgres_catalogue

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
            "0003_users_ownership"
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


def test_cli_catalogue_inspection_uses_test_postgresql(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    from main import main

    monkeypatch.setenv("DOCUMENT_LIBRARY_ENV", "test")
    import_dir = tmp_path / "incoming"
    storage_dir = tmp_path / "stored"
    import_dir.mkdir()
    source = import_dir / f"{_unique_name('cli')}.txt"
    source.write_text("CLI preview content", encoding="utf-8")
    outcome = import_file(source, import_dir=import_dir, storage_dir=storage_dir)
    assert outcome.document is not None
    monkeypatch.setattr("main.STORAGE_DIR", storage_dir)

    main(["inspect", str(outcome.document["id"])])

    output = capsys.readouterr().out
    assert outcome.document["name"] in output
    assert "CLI preview content" in output


def test_streamlit_inspection_uses_test_postgresql(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    import document_agent.api as api
    import document_agent.api_client as api_client_module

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
                return self._request("GET", f"/documents/{document_id}")

            def upload(self, filename: str, content: bytes):
                result = self._request(
                    "POST",
                    "/documents/upload",
                    files={"file": (filename, content, "text/plain")},
                )
                type(self).uploaded_document_id = result["document"]["id"]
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
            app.number_input[0].set_value(
                InProcessAPIClient.uploaded_document_id
            )
            next(
                button
                for button in app.button
                if button.label == "Inspect document"
            ).click()
            app.run()

            assert app.subheader[0].value == name
            assert any(
                "Database-backed Streamlit preview" in item.value
                for item in app.text
            )
            assert not app.exception
