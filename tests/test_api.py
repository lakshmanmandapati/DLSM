"""FastAPI tests isolated to the PostgreSQL test database."""

import os
from io import BytesIO
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import NoReturn
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from sqlalchemy import delete, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from document_agent.catalogue import (
    CatalogueError,
    create_collection,
    get_document_by_id,
    update_document,
)
from document_agent.database import DatabaseConfigurationError, get_engine
from document_agent.db_models import (
    CollectionModel,
    DocumentModel,
    UserModel,
    UserSessionModel,
    VersionModel,
)


@pytest.fixture(scope="module")
def api_test_engine():
    original_environment = os.environ.get("DOCUMENT_LIBRARY_ENV")
    os.environ["DOCUMENT_LIBRARY_ENV"] = "test"
    engine = None
    try:
        try:
            engine = get_engine("test")
        except DatabaseConfigurationError as error:
            pytest.skip(f"PostgreSQL API tests require test configuration: {error}")
        if engine.url.database != "document_library_test":
            pytest.fail("Refusing API tests outside document_library_test.")
        try:
            with engine.connect() as connection:
                database, server_version = connection.exec_driver_sql(
                    """
                    SELECT current_database(),
                           current_setting('server_version_num')::integer
                    """
                ).one()
        except SQLAlchemyError as error:
            pytest.skip(
                "PostgreSQL API tests require an available test database: "
                f"{error}"
            )
        if database != "document_library_test":
            pytest.fail("Connected database is not document_library_test.")
        if server_version // 10000 != 18:
            pytest.skip("PostgreSQL 18 is required for API integration tests.")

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


@pytest.fixture
def api_client(
    api_test_engine,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from document_agent import api

    incoming = tmp_path / "incoming"
    managed = tmp_path / "managed"
    incoming.mkdir()
    managed.mkdir()
    monkeypatch.setattr(api, "IMPORT_DIR", incoming)
    monkeypatch.setattr(api, "STORAGE_DIR", managed)

    with TestClient(api.app) as client:
        yield client

    with Session(api_test_engine) as session:
        user_ids = select(UserModel.id).where(
            UserModel.username.like("stage7-test-%")
        )
        document_ids = select(DocumentModel.id).where(
            or_(
                DocumentModel.name.like("stage5-test-%"),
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
        session.execute(
            delete(UserModel).where(UserModel.id.in_(user_ids))
        )
        session.execute(
            delete(CollectionModel).where(
                CollectionModel.name.like("stage5-test-%")
            )
        )
        session.commit()


def _upload_name() -> str:
    return f"stage5-test-{uuid4().hex}.txt"


def _create_account(
    client: TestClient,
    username: str | None = None,
) -> dict[str, object]:
    name = username or f"stage7-test-{uuid4().hex}"
    password = "Stage7 test password!"
    registered = client.post(
        "/auth/register",
        json={"username": name, "password": password},
    )
    assert registered.status_code == 201
    login = client.post(
        "/auth/login",
        json={"username": name, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    return {
        "id": registered.json()["id"],
        "username": name,
        "password": password,
        "token": token,
    }


@pytest.fixture
def authenticated_api_client(api_client: TestClient) -> TestClient:
    _create_account(api_client)
    return api_client


def test_upload_list_and_detail_do_not_expose_storage_path(
    authenticated_api_client: TestClient,
) -> None:
    api_client = authenticated_api_client
    filename = _upload_name()
    response = api_client.post(
        "/documents/upload",
        files={"file": (filename, b"API document contents", "text/plain")},
    )

    assert response.status_code == 201
    uploaded = response.json()["document"]
    assert uploaded["name"] == filename
    assert "storage_path" not in uploaded
    assert len(uploaded["sha256"]) == 64

    collection_name = f"stage5-test-{uuid4().hex}"
    collection = create_collection(collection_name)
    update_document(uploaded["id"], collection_id=collection["id"])

    listed = api_client.get("/documents", params={"file_type": "TXT", "limit": 100})
    assert listed.status_code == 200
    listed_document = next(
        document
        for document in listed.json()
        if document["id"] == uploaded["id"]
    )
    assert listed_document["collection_name"] == collection_name

    detail = api_client.get(f"/documents/{uploaded['id']}")
    assert detail.status_code == 200
    assert detail.json()["collection_id"] == collection["id"]
    assert detail.json()["versions"][0]["version_number"] == 1
    assert detail.json()["preview"] == "API document contents"
    assert detail.json()["preview_message"] is None
    assert detail.json()["preview_truncated"] is False
    assert "storage_path" not in detail.json()
    assert "storage_path" not in detail.json()["versions"][0]


def test_api_duplicate_unsupported_and_unknown_document_responses(
    authenticated_api_client: TestClient,
) -> None:
    api_client = authenticated_api_client
    contents = f"unique API upload {uuid4().hex}".encode()
    first = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), contents, "text/plain")},
    )
    duplicate = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), contents, "text/plain")},
    )
    unsupported = api_client.post(
        "/documents/upload",
        files={"file": ("unsupported.png", b"image bytes", "image/png")},
    )

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert "Identical content" in duplicate.json()["detail"]
    assert unsupported.status_code == 415
    missing = api_client.get("/documents/2147483647")
    assert missing.status_code == 404
    assert missing.json()["detail"] == "Document ID was not found."


def test_api_preview_is_bounded(authenticated_api_client: TestClient) -> None:
    api_client = authenticated_api_client
    content = b"x" * 1500
    uploaded = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), content, "text/plain")},
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document"]["id"]

    detail = api_client.get(f"/documents/{document_id}")

    assert detail.status_code == 200
    assert len(detail.json()["preview"]) == 1000
    assert detail.json()["preview_truncated"] is True
    assert detail.json()["preview_message"] is None


def test_api_preview_reports_missing_and_unreadable_managed_files(
    authenticated_api_client: TestClient,
) -> None:
    api_client = authenticated_api_client
    from document_agent import api

    missing_upload = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), b"file to remove", "text/plain")},
    )
    assert missing_upload.status_code == 201
    missing_id = missing_upload.json()["document"]["id"]
    missing_record = get_document_by_id(missing_id)
    assert missing_record is not None
    (api.STORAGE_DIR / missing_record["storage_path"]).unlink()

    missing_detail = api_client.get(f"/documents/{missing_id}")
    assert missing_detail.status_code == 200
    assert missing_detail.json()["preview"] is None
    assert missing_detail.json()["preview_message"] == (
        "The managed file is missing or unreadable."
    )

    unreadable_upload = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), b"valid utf-8", "text/plain")},
    )
    assert unreadable_upload.status_code == 201
    unreadable_id = unreadable_upload.json()["document"]["id"]
    unreadable_record = get_document_by_id(unreadable_id)
    assert unreadable_record is not None
    (api.STORAGE_DIR / unreadable_record["storage_path"]).write_bytes(b"\xff")

    unreadable_detail = api_client.get(f"/documents/{unreadable_id}")
    assert unreadable_detail.status_code == 200
    assert unreadable_detail.json()["preview"] is None
    assert unreadable_detail.json()["preview_message"] == (
        "The managed file is missing or unreadable."
    )


def test_api_validates_filters_and_reports_ocr_requirement(
    authenticated_api_client: TestClient,
) -> None:
    api_client = authenticated_api_client
    assert api_client.get("/documents", params={"limit": 0}).status_code == 422
    assert api_client.get("/documents", params={"limit": 101}).status_code == 422
    assert api_client.get("/documents", params={"file_type": "DOCX"}).status_code == 422

    specification = api_client.get("/openapi.json")
    assert specification.status_code == 200
    assert "/documents/upload" in specification.json()["paths"]
    assert api_client.get("/docs").status_code == 200

    pdf_buffer = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.write(pdf_buffer)
    response = api_client.post(
        "/documents/upload",
        files={
            "file": (
                f"stage5-test-{uuid4().hex}.pdf",
                pdf_buffer.getvalue(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 422
    assert "OCR may be required" in response.json()["detail"]


def test_database_errors_are_reported_without_internal_details(
    authenticated_api_client: TestClient,
) -> None:
    api_client = authenticated_api_client
    from document_agent import api

    def unavailable_session() -> NoReturn:
        raise CatalogueError("private database connection detail")

    api.app.dependency_overrides[api.get_db_session] = unavailable_session
    try:
        response = api_client.get("/documents")
    finally:
        api.app.dependency_overrides.clear()

    assert response.status_code == 503
    assert "private database connection detail" not in response.text
    assert response.json()["detail"] == "The document catalogue is temporarily unavailable."


def test_document_routes_reject_unauthenticated_requests(
    api_client: TestClient,
) -> None:
    account = _create_account(api_client)
    uploaded = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), b"private", "text/plain")},
    )
    assert uploaded.status_code == 201
    document_id = uploaded.json()["document"]["id"]
    api_client.headers.pop("Authorization")

    assert api_client.get("/documents").status_code == 401
    assert api_client.get(f"/documents/{document_id}").status_code == 401
    assert api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), b"unauthenticated", "text/plain")},
    ).status_code == 401
    assert account["id"] is not None


def test_authenticated_account_cannot_access_ownerless_legacy_document(
    api_client: TestClient,
    api_test_engine,
) -> None:
    _create_account(api_client)
    legacy_name = _upload_name()
    with Session(api_test_engine) as session:
        legacy = DocumentModel(
            name=legacy_name,
            file_type="TXT",
            file_size=12,
            sha256=hashlib.sha256(b"legacy content").hexdigest(),
            storage_path=f"legacy-{uuid4().hex}.txt",
        )
        session.add(legacy)
        session.commit()
        legacy_id = legacy.id

    listed = api_client.get("/documents")
    assert listed.status_code == 200
    assert all(document["id"] != legacy_id for document in listed.json())

    detail = api_client.get(f"/documents/{legacy_id}")
    assert detail.status_code == 404
    assert detail.json()["detail"] == "Document ID was not found."


def test_authentication_failures_are_generic_and_logout_revokes_session(
    api_client: TestClient,
    api_test_engine,
) -> None:
    account = _create_account(api_client)
    token_hash = hashlib.sha256(str(account["token"]).encode()).hexdigest()
    with Session(api_test_engine) as session:
        user = session.get(UserModel, account["id"])
        auth_session = session.scalar(
            select(UserSessionModel).where(UserSessionModel.token_hash == token_hash)
        )
        assert user is not None
        assert user.password_hash != account["password"]
        assert user.password_hash.startswith("$argon2id$")
        assert auth_session is not None
        assert auth_session.token_hash != account["token"]

    api_client.headers.pop("Authorization")

    unknown = api_client.post(
        "/auth/login",
        json={"username": f"stage7-test-{uuid4().hex}", "password": account["password"]},
    )
    wrong_password = api_client.post(
        "/auth/login",
        json={"username": account["username"], "password": "Wrong password value"},
    )
    assert unknown.status_code == wrong_password.status_code == 401
    assert unknown.json()["detail"] == wrong_password.json()["detail"]

    api_client.headers["Authorization"] = f"Bearer {account['token']}"
    assert api_client.get("/auth/me").json()["id"] == account["id"]
    assert api_client.post("/auth/logout").status_code == 204
    assert api_client.get("/documents").status_code == 401


def test_registration_normalizes_usernames_and_rejects_duplicates(
    api_client: TestClient,
) -> None:
    username = f"stage7-test-{uuid4().hex}"
    password = "Stage7 test password!"
    first = api_client.post(
        "/auth/register",
        json={"username": username.upper(), "password": password},
    )
    duplicate = api_client.post(
        "/auth/register",
        json={"username": username, "password": password},
    )

    assert first.status_code == 201
    assert first.json()["username"] == username
    assert duplicate.status_code == 409


def test_expired_session_is_rejected(
    api_client: TestClient,
    api_test_engine,
) -> None:
    account = _create_account(api_client)
    token_hash = hashlib.sha256(str(account["token"]).encode()).hexdigest()
    with Session(api_test_engine) as session:
        auth_session = session.scalar(
            select(UserSessionModel).where(UserSessionModel.token_hash == token_hash)
        )
        assert auth_session is not None
        now = datetime.now(timezone.utc)
        auth_session.created_at = now - timedelta(hours=2)
        auth_session.expires_at = now - timedelta(hours=1)
        session.commit()

    assert api_client.get("/documents").status_code == 401


def test_two_accounts_cannot_access_each_others_documents_or_duplicates(
    api_client: TestClient,
) -> None:
    account_a = _create_account(api_client)
    content = f"same content for separate users {uuid4().hex}".encode()
    document_a = api_client.post(
        "/documents/upload",
        params={"owner_id": "999999"},
        files={
            "file": (_upload_name(), content, "text/plain"),
            "owner_id": (None, "999999"),
        },
    )
    assert document_a.status_code == 201
    document_a_id = document_a.json()["document"]["id"]

    account_b = _create_account(api_client)
    document_b = api_client.post(
        "/documents/upload",
        files={"file": (_upload_name(), content, "text/plain")},
    )
    assert document_b.status_code == 201
    document_b_id = document_b.json()["document"]["id"]
    assert document_b_id != document_a_id

    assert get_document_by_id(document_a_id)["owner_id"] == account_a["id"]
    assert get_document_by_id(document_b_id)["owner_id"] == account_b["id"]

    api_client.headers["Authorization"] = f"Bearer {account_a['token']}"
    list_a = api_client.get("/documents").json()
    assert [document["id"] for document in list_a] == [document_a_id]
    hidden_b = api_client.get(f"/documents/{document_b_id}")
    assert hidden_b.status_code == 404
    assert hidden_b.json()["detail"] == "Document ID was not found."

    api_client.headers["Authorization"] = f"Bearer {account_b['token']}"
    list_b = api_client.get("/documents").json()
    assert [document["id"] for document in list_b] == [document_b_id]
    hidden_a = api_client.get(f"/documents/{document_a_id}")
    assert hidden_a.status_code == 404

    api_client.headers["Authorization"] = f"Bearer {account_a['token']}"
    own_detail = api_client.get(f"/documents/{document_a_id}")
    assert own_detail.status_code == 200
    assert own_detail.json()["preview"] == content.decode()
    assert "owner_id" not in own_detail.json()


def test_concurrent_same_owner_duplicate_upload_returns_conflict_once(
    api_client: TestClient,
) -> None:
    account = _create_account(api_client)
    from document_agent import api

    content = f"concurrent duplicate {uuid4().hex}".encode()
    filename = _upload_name()

    def upload_once():
        with TestClient(api.app) as concurrent_client:
            concurrent_client.headers["Authorization"] = (
                f"Bearer {account['token']}"
            )
            return concurrent_client.post(
                "/documents/upload",
                files={"file": (filename, content, "text/plain")},
            )

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(lambda _: upload_once(), range(2)))

    assert sorted(response.status_code for response in responses) == [201, 409]
    duplicate = next(response for response in responses if response.status_code == 409)
    assert "Identical content" in duplicate.json()["detail"]
    documents = api_client.get("/documents").json()
    assert len(documents) == 1
    assert len(list(api.STORAGE_DIR.iterdir())) == 1
