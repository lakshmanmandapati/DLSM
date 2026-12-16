import asyncio
import datetime
import hashlib
import json
import uuid

import numpy as np
import pymupdf
import pytest
import pytest_asyncio
from celery.exceptions import SoftTimeLimitExceeded
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, func, select

from app.api import deps
from app.api.v1 import chat as chat_module
from app.core import security
from app.core.config import settings
from app.main import app
from app.models import AuditLog
from app.models import ChatMessage, ChatSession, Feedback
from app.models import Chunk, ChunkEmbedding
from app.models import Document
from app.models import Organization
from app.models import User
from app.services import embedding_map
from app.services import document_information
from app.services import storage as storage_module
from app.services.embedding import EmbeddingService
from app.services.retrieval import RetrievalService
from app.tasks import ingestion
from app.services.topics import INFORMATION_JOB_KEY, INFORMATION_PROFILE_KEY
from tests.conftest import database_available
from tests.sqlite_harness import make_sqlite_factory

API = settings.API_V1_STR
TEXT = ("Refunds are available within thirty days of purchase. " * 40).encode()


def _backends():
    available, reason = database_available()
    return [
        pytest.param("sqlite", id="sqlite"),
        pytest.param(
            "postgres",
            id="postgres",
            marks=pytest.mark.skipif(not available, reason=f"Tier 2: {reason or 'no database'}"),
        ),
    ]


@pytest.fixture(autouse=True)
def fast_password_hashing(monkeypatch):
    monkeypatch.setattr(
        security, "get_password_hash", lambda p: "test$" + hashlib.sha256(p.encode()).hexdigest()
    )
    monkeypatch.setattr(
        security,
        "verify_password",
        lambda p, h: h == "test$" + hashlib.sha256(p.encode()).hexdigest(),
    )


@pytest.fixture(autouse=True)
def no_rate_limits(monkeypatch):
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)


@pytest.fixture
def store_dir(monkeypatch, tmp_path):
    root = tmp_path / "store"
    monkeypatch.setattr(settings, "STORAGE_BACKEND", "local")
    monkeypatch.setattr(settings, "LOCAL_STORAGE_DIR", str(root))
    storage_module.reset_storage_cache()
    yield root
    storage_module.reset_storage_cache()


@pytest.fixture
def queued(monkeypatch):
    """Celery mode with `.delay` replaced by a spy -- no Redis needed."""
    calls: list[str] = []
    monkeypatch.setattr(settings, "INGESTION_MODE", "celery")
    monkeypatch.setattr(ingestion.process_document_task, "delay", lambda document_id: calls.append(document_id))
    return calls


@pytest.fixture
def searches(monkeypatch):
    """RetrievalService.search replaced by a fake that records its calls."""
    calls: list[dict] = []
    results: list[dict] = []

    async def fake_search(**kwargs):
        calls.append(kwargs)
        return list(results)

    monkeypatch.setattr(RetrievalService, "search", staticmethod(fake_search))
    return {"calls": calls, "results": results}


@pytest_asyncio.fixture(params=_backends())
async def env(request, monkeypatch, store_dir, queued, use_mock_providers):
    created_orgs: list[str] = []
    engine = None
    if request.param == "sqlite":
        engine, factory = await make_sqlite_factory()

        async def override_get_db():
            async with factory() as session:
                yield session

        app.dependency_overrides[deps.get_db] = override_get_db
    else:
        from app.db.session import SessionLocal as factory  # noqa: N813

    monkeypatch.setattr(ingestion, "SessionLocal", factory)
    monkeypatch.setattr(chat_module, "SessionLocal", factory)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        harness = Env(client, factory, created_orgs, queued)
        harness.headers = await harness.sign_up()
        harness.documents_repository_id = await harness.make_documents_repository("Handbooks")

        async def current_user(db=Depends(deps.get_db), token=Depends(deps.reusable_oauth2)):
            if token in harness.foreign_users:
                return await db.get(User, harness.foreign_users[token])
            return await deps.get_current_active_user(await deps.get_current_user(db, token))

        app.dependency_overrides[deps.get_current_active_user] = current_user
        try:
            yield harness
        finally:
            app.dependency_overrides.pop(deps.get_current_active_user, None)

    app.dependency_overrides.pop(deps.get_db, None)
    if engine is not None:
        await engine.dispose()
    else:
        async with factory() as session:
            for org_id in created_orgs:
                await session.execute(delete(Organization).where(Organization.id == uuid.UUID(org_id)))
            await session.commit()


class Env:
    def __init__(self, client, factory, created_orgs, queued):
        self.client = client
        self.factory = factory
        self.created_orgs = created_orgs
        self.queued = queued
        self.headers: dict = {}
        self.documents_repository_id = ""
        self.foreign_users = {}

    async def sign_up(self) -> dict:
        username = f"user-{uuid.uuid4().hex[:12]}"
        password = "a-perfectly-fine-password"
        signup = await self.client.post(f"{API}/auth/signup", json={"username": username, "password": password, "confirm_password": password})
        assert signup.status_code == 201, signup.text
        self.created_orgs.append(signup.json()["org_id"])
        login = await self.client.post(f"{API}/auth/login", data={"username": username, "password": password})
        return {"Authorization": f"Bearer {login.json()['access_token']}"}

    async def make_documents_repository(self, name: str, headers=None) -> str:
        response = await self.client.post(
            f"{API}/documents_repositories/", headers=headers or self.headers, json={"name": name}
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    async def upload(self, name="policy.txt", data=TEXT) -> dict:
        response = await self.client.post(
            f"{API}/documents/upload",
            headers=self.headers,
            data={"documents_repository_id": self.documents_repository_id},
            files=[("files", (name, data, "text/plain"))],
        )
        assert response.status_code == 202, response.text
        return response.json()[0]

    async def set_document(self, document_id: str, **values) -> None:
        async with self.factory() as session:
            document = await session.get(Document, uuid.UUID(document_id))
            for key, value in values.items():
                setattr(document, key, value)
            await session.commit()

    async def add_chunks(self, document_id: str, count: int) -> list[str]:
        ids = []
        async with self.factory() as session:
            for index in range(count):
                chunk = Chunk(document_id=uuid.UUID(document_id), content=f"Chunk number {index}.",
                              chunk_index=index, page_number=index + 1, meta_data={})
                session.add(chunk)
                await session.flush()
                ids.append(str(chunk.id))
            await session.commit()
        return ids

    async def foreign_account(self) -> dict:
        """Exercise resource isolation for a legacy account through a test-only identity override."""
        token = uuid.uuid4().hex
        async with self.factory() as session:
            organization = Organization(name="Foreign organization")
            session.add(organization)
            await session.flush()
            user = User(
                username=f"other-{token}", org_id=organization.id, hashed_password="unused",
                created_at=datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=1),
            )
            session.add(user)
            await session.commit()
            self.created_orgs.append(str(organization.id))
            self.foreign_users[token] = user.id
        return {"Authorization": f"Bearer {token}"}

    async def count(self, model, *where) -> int:
        async with self.factory() as session:
            return (await session.execute(select(func.count()).select_from(model).where(*where))).scalar_one()

    async def audit_actions(self) -> list[str]:
        async with self.factory() as session:
            rows = await session.execute(select(AuditLog.action).order_by(AuditLog.created_at))
            return [row[0] for row in rows]

    async def new_session(self) -> str:
        response = await self.client.post(
            f"{API}/chat/sessions", headers=self.headers, json={"documents_repository_id": self.documents_repository_id}
        )
        assert response.status_code == 201, response.text
        return response.json()["id"]

    async def stream(self, session_id: str, body: dict) -> list[tuple[str, dict]]:
        """POST to the streaming endpoint and parse the SSE events."""
        response = await self.client.post(
            f"{API}/chat/sessions/{session_id}/messages/stream", headers=self.headers, json=body
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        events = []
        for frame in response.text.split("\n\n"):
            if not frame.strip():
                continue
            lines = dict(line.split(": ", 1) for line in frame.split("\n"))
            events.append((lines["event"], json.loads(lines["data"])))
        return events


class TestRepositoryInformation:
    def test_same_topic_retains_multiple_passages_on_one_page(self):
        first_id, second_id = uuid.uuid4(), uuid.uuid4()
        topic, = document_information._collapse_labels([
            document_information._Topic("Payment rules", "Domestic terms are thirty days.", {0}),
            document_information._Topic("Payment rules", "International sales incur a fee.", {1}),
        ])
        result = document_information._topic_entry(topic, {
            0: document_information._Source(first_id, 1),
            1: document_information._Source(second_id, 1),
        })
        assert result["summary"] == "Domestic terms are thirty days. International sales incur a fee."
        assert [source["chunk_id"] for source in result["sources"]] == [str(first_id), str(second_id)]

    async def test_same_topic_retains_the_details_and_sources_of_both_files(self, env):
        files = (
            ("payment-terms.txt", b"Net thirty for domestic purchases", "Domestic purchases are due in thirty days."),
            ("payment-fees.txt", b"A fee applies to international sales", "International sales incur a fee."),
        )
        sources = set()
        for filename, content, summary in files:
            document = await env.upload(filename, content)
            chunk_id, = await env.add_chunks(document["id"], 1)
            sources.add((document["id"], chunk_id))
            await env.set_document(document["id"], status="completed", meta_data={INFORMATION_PROFILE_KEY: {
                "version": 2, "status": "complete", "topics": [{
                    "label": "Payments", "summary": summary, "sources": [{"chunk_id": chunk_id, "page_number": 1}],
                }],
            }})

        path = f"{API}/documents_repositories/{env.documents_repository_id}/information"
        response = await env.client.get(path, headers=env.headers)
        assert response.status_code == 200, response.text
        topic, = response.json()["topics"]
        assert topic["document_count"] == 2
        assert all(summary in topic["summary"] for _, _, summary in files)
        assert {(source["document_id"], source["chunk_id"]) for source in topic["sources"]} == sources

    async def test_upload_is_searchable_while_opted_in_topic_analysis_runs(self, env, monkeypatch):
        monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
        monkeypatch.setattr(settings, "GROQ_API_KEY", "fake-key")
        monkeypatch.setattr(settings, "INFORMATION_PROFILING_ENABLED", True)
        submitted = []
        monkeypatch.setattr(ingestion, "dispatch_information", lambda doc, job: submitted.append((doc, job)))

        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Payment terms require settlement within thirty days.")
            pdf.new_page()
            pdf.new_page().insert_text((72, 72), "Purchase orders require a written approval.")
            uploaded = await env.upload("rules.pdf", pdf.tobytes())
        doc_id = uploaded["id"]
        assert await ingestion.async_process_document(doc_id) == "completed"
        assert len(submitted) == 1 and submitted[0][0] == doc_id

        analyzing, release = asyncio.Event(), asyncio.Event()

        async def propose(prompt, body, allowed):
            assert "Payment terms" in body and "Purchase orders" in body
            analyzing.set()
            await release.wait()
            return [document_information._Topic("Business rules", "Payment and approval rules.", allowed)]

        monkeypatch.setattr(document_information, "_propose", propose)
        task = asyncio.create_task(ingestion.process_information(*submitted[0]))
        try:
            await asyncio.wait_for(analyzing.wait(), timeout=5)
            response = await env.client.get(f"{API}/documents/{doc_id}", headers=env.headers)
            assert response.json()["status"] == "completed"
            assert response.json()["meta_data"][INFORMATION_JOB_KEY]["state"] == "running"
            assert "checkpoint" not in response.json()["meta_data"][INFORMATION_JOB_KEY]
            if env.factory.kw["bind"].dialect.name == "postgresql":
                def embedding_down(_query):
                    raise ConnectionError("provider offline")

                monkeypatch.setattr(EmbeddingService, "get_embedding", embedding_down)
                search = await env.client.post(f"{API}/search/", headers=env.headers, json={
                    "query": "settlement", "documents_repository_id": env.documents_repository_id,
                })
                assert search.status_code == 200, search.text
                assert search.json()["results"][0]["match_type"] == "keyword"
                with monkeypatch.context() as mock_answer:
                    mock_answer.setattr(settings, "LLM_PROVIDER", "mock")
                    session = await env.new_session()
                    reply = await env.client.post(f"{API}/chat/sessions/{session}/messages",
                        headers=env.headers, json={"message": "settlement", "mode": "rag"})
                    assert reply.status_code == 200, reply.text
                    assert reply.json()["citations"][0]["document_id"] == doc_id
                    events = await env.stream(session, {"message": "settlement", "mode": "rag"})
                    assert [body for kind, body in events if kind == "done"][-1]["citations"][0]["document_id"] == doc_id
        finally:
            release.set()
            await task

        path = f"{API}/documents_repositories/{env.documents_repository_id}"
        detail = await env.client.get(path, headers=env.headers)
        assert "information" not in detail.json()
        inventory = await env.client.get(path + "/information?limit=1", headers=env.headers)
        result = inventory.json()
        assert inventory.status_code == 200, inventory.text
        assert result["profiled_count"] == 1 and result["partial_count"] == 0
        assert (result["pages_reviewed"], result["blank_pdf_pages"], result["total_pdf_pages"]) == (2, 1, 3)
        assert result["topics"][0]["document_id"] == doc_id
        assert (await env.client.get(path + "/information?offset=1", headers=env.headers)).json()["topics"] == []

    async def test_profile_retry_resumes_without_reindexing(self, env, monkeypatch):
        uploaded = await env.upload("retry.txt")
        doc_id = uploaded["id"]
        assert await ingestion.async_process_document(doc_id) == "completed"
        monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
        monkeypatch.setattr(settings, "GROQ_API_KEY", "fake-key")
        submitted = []
        monkeypatch.setattr(ingestion, "dispatch_information", lambda doc, job: submitted.append((doc, job)))
        endpoint = f"{API}/documents/{doc_id}/information"
        monkeypatch.setattr(settings, "INFORMATION_PROFILING_ENABLED", False)
        assert (await env.client.post(endpoint, headers=env.headers)).status_code == 409
        assert submitted == []
        monkeypatch.setattr(settings, "INFORMATION_PROFILING_ENABLED", True)
        assert (await env.client.post(endpoint, headers=env.headers)).status_code == 202

        async def interrupted(_db, _document, count, _pages, *, checkpoint, on_checkpoint, **kwargs):
            assert checkpoint is None
            assert count > 0
            await on_checkpoint({"reviewed": [0], "topics": []})
            raise SoftTimeLimitExceeded

        monkeypatch.setattr(ingestion, "profile_document", interrupted)
        await ingestion.process_information(*submitted[0])

        async def resumed(_db, _document, count, _pages, *, checkpoint, **kwargs):
            assert checkpoint == {"reviewed": [0], "topics": []}
            return {"version": 2, "status": "complete", "chunks_reviewed": count, "topics": []}

        async with env.factory() as db:
            original_ids = set((await db.scalars(select(Chunk.id).where(Chunk.document_id == uuid.UUID(doc_id)))).all())
        monkeypatch.setattr(ingestion, "profile_document", resumed)
        await ingestion.process_information(*submitted[0])
        async with env.factory() as db:
            document = await db.get(Document, uuid.UUID(doc_id))
            assert document.status == "completed"
            assert document.meta_data[INFORMATION_PROFILE_KEY]["status"] == "complete"
            remaining_ids = set((await db.scalars(select(Chunk.id).where(Chunk.document_id == uuid.UUID(doc_id)))).all())
        assert original_ids == remaining_ids


class TestDocumentsRepositories:
    async def test_get_one_with_counts(self, env):
        first = await env.upload("a.txt")
        await env.upload("b.txt", TEXT + b"different")
        await env.set_document(first["id"], status="completed")

        response = await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}", headers=env.headers)

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["name"] == "Handbooks"
        assert body["document_count"] == 2 and body["ready_count"] == 1

    async def test_rename_is_audited(self, env):
        response = await env.client.patch(
            f"{API}/documents_repositories/{env.documents_repository_id}", headers=env.headers, json={"name": "  Policies "}
        )
        assert response.status_code == 200, response.text
        assert response.json()["name"] == "Policies"
        assert "documents_repository.rename" in await env.audit_actions()

    async def test_a_blank_name_is_refused(self, env):
        response = await env.client.patch(
            f"{API}/documents_repositories/{env.documents_repository_id}", headers=env.headers, json={"name": ""}
        )
        assert response.status_code == 422

    async def test_another_organizations_documents_repository_is_not_found(self, env):
        other = await env.foreign_account()
        for method in ("get", "patch", "delete"):
            kwargs = {"json": {"name": "x"}} if method == "patch" else {}
            response = await getattr(env.client, method)(
                f"{API}/documents_repositories/{env.documents_repository_id}", headers=other, **kwargs
            )
            assert response.status_code == 404, method

    async def test_delete_takes_everything_with_it(self, env, store_dir):
        document = await env.upload()
        await env.add_chunks(document["id"], 3)
        await env.new_session()
        assert any(store_dir.rglob("*.txt"))

        response = await env.client.delete(f"{API}/documents_repositories/{env.documents_repository_id}", headers=env.headers)

        assert response.status_code == 204, response.text
        assert await env.count(Document) == 0
        assert await env.count(Chunk) == 0
        assert await env.count(ChatSession) == 0
        assert not any(store_dir.rglob("*.txt")), "the stored file must be removed too"
        assert "documents_repository.delete" in await env.audit_actions()


class TestDocuments:
    async def test_get_one(self, env):
        document = await env.upload()
        response = await env.client.get(f"{API}/documents/{document['id']}", headers=env.headers)
        assert response.status_code == 200 and response.json()["filename"] == "policy.txt"

    async def test_rename_keeps_the_real_extension(self, env):
        document = await env.upload()
        response = await env.client.patch(
            f"{API}/documents/{document['id']}", headers=env.headers,
            json={"filename": "../Refund rules.exe"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["filename"] == "Refund rules.exe.txt"
        assert "document.rename" in await env.audit_actions()

    async def test_delete_removes_chunks_and_file(self, env, store_dir):
        document = await env.upload()
        await env.add_chunks(document["id"], 4)

        response = await env.client.delete(f"{API}/documents/{document['id']}", headers=env.headers)

        assert response.status_code == 204, response.text
        assert await env.count(Chunk) == 0
        assert not any(store_dir.rglob("*.txt"))
        assert "document.delete" in await env.audit_actions()
        missing = await env.client.get(f"{API}/documents/{document['id']}", headers=env.headers)
        assert missing.status_code == 404

    async def test_another_organization_cannot_touch_it(self, env):
        document = await env.upload()
        other = await env.foreign_account()
        url = f"{API}/documents/{document['id']}"
        assert (await env.client.delete(url, headers=other)).status_code == 404
        assert (await env.client.get(f"{url}/chunks", headers=other)).status_code == 404
        assert await env.count(Document) == 1

    async def test_reindex_requeues_a_finished_document(self, env):
        document = await env.upload()
        await env.set_document(document["id"], status="failed", error_message="OCR missing")
        env.queued.clear()

        response = await env.client.post(
            f"{API}/documents/{document['id']}/reindex", headers=env.headers,
            json={"chunk_size": 300, "chunk_overlap": 30},
        )

        assert response.status_code == 202, response.text
        body = response.json()
        assert body["status"] == "pending" and body["error_message"] is None
        assert body["meta_data"]["chunk_size"] == 300
        assert env.queued == [document["id"]]
        assert "document.reindex" in await env.audit_actions()

    async def test_reindex_refuses_a_busy_document(self, env):
        document = await env.upload()  # still "pending"
        response = await env.client.post(f"{API}/documents/{document['id']}/reindex", headers=env.headers)
        assert response.status_code == 409

    async def test_reindex_refuses_a_quarantined_file(self, env):
        document = await env.upload()
        await env.set_document(document["id"], status="failed", meta_data={"quarantined": True})
        response = await env.client.post(f"{API}/documents/{document['id']}/reindex", headers=env.headers)
        assert response.status_code == 410

    async def test_reindex_validates_the_chunk_options(self, env):
        document = await env.upload()
        await env.set_document(document["id"], status="completed")
        response = await env.client.post(
            f"{API}/documents/{document['id']}/reindex", headers=env.headers,
            json={"chunk_size": 100, "chunk_overlap": 100},
        )
        assert response.status_code == 422

    async def test_chunks_around_a_citation(self, env):
        document = await env.upload()
        ids = await env.add_chunks(document["id"], 8)

        response = await env.client.get(
            f"{API}/documents/{document['id']}/chunks", headers=env.headers,
            params={"around": ids[4], "window": 1},
        )

        assert response.status_code == 200, response.text
        assert [c["chunk_index"] for c in response.json()] == [3, 4, 5]

    async def test_chunks_from_the_start(self, env):
        document = await env.upload()
        await env.add_chunks(document["id"], 8)
        response = await env.client.get(
            f"{API}/documents/{document['id']}/chunks", headers=env.headers, params={"window": 1}
        )
        assert [c["chunk_index"] for c in response.json()] == [0, 1, 2]

    async def test_chunks_can_be_browsed_from_a_chunk_index(self, env):
        document = await env.upload()
        await env.add_chunks(document["id"], 19)
        url = f"{API}/documents/{document['id']}/chunks"
        response = await env.client.get(url, headers=env.headers, params={"start": 11, "window": 5})
        assert response.status_code == 200
        assert [row["chunk_index"] for row in response.json()] == list(range(11, 19))
        too_large = await env.client.get(url, headers=env.headers, params={"start": 2**31})
        assert too_large.status_code == 422

    async def test_a_stale_citation_is_404(self, env):
        document = await env.upload()
        response = await env.client.get(
            f"{API}/documents/{document['id']}/chunks", headers=env.headers,
            params={"around": str(uuid.uuid4())},
        )
        assert response.status_code == 404


def _chunk_result(document_id: str, number: int = 1) -> dict:
    return {
        "chunk_id": uuid.uuid4(),
        "document_id": uuid.UUID(document_id),
        "filename": "policy.txt",
        "page_number": 2,
        "chunk_index": number,
        "content": "Refunds are available within thirty days of purchase.",
        "score": 0.81,
        "meta_data": {},
    }


class TestChatHistory:
    async def test_rename_and_list_by_documents_repository(self, env):
        session_id = await env.new_session()
        other_documents_repository = await env.make_documents_repository("Other")
        await env.client.post(f"{API}/chat/sessions", headers=env.headers, json={"documents_repository_id": other_documents_repository})

        renamed = await env.client.patch(
            f"{API}/chat/sessions/{session_id}", headers=env.headers, json={"title": "Refunds"}
        )
        assert renamed.status_code == 200 and renamed.json()["title"] == "Refunds"

        listed = await env.client.get(
            f"{API}/chat/sessions", headers=env.headers, params={"documents_repository_id": env.documents_repository_id}
        )
        assert [s["id"] for s in listed.json()] == [session_id]

    async def test_someone_elses_session_cannot_be_renamed(self, env):
        session_id = await env.new_session()
        other = await env.foreign_account()
        response = await env.client.patch(
            f"{API}/chat/sessions/{session_id}", headers=other, json={"title": "mine now"}
        )
        assert response.status_code == 404

    async def test_the_answer_is_saved_with_mode_and_model(self, env, searches):
        document = await env.upload()
        searches["results"].append(_chunk_result(document["id"]))
        session_id = await env.new_session()

        response = await env.client.post(
            f"{API}/chat/sessions/{session_id}/messages", headers=env.headers,
            json={"message": "How long do refunds take?"},
        )
        assert response.status_code == 200, response.text

        messages = (await env.client.get(f"{API}/chat/sessions/{session_id}/messages",
                                         headers=env.headers)).json()
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[1]["mode"] == "rag" and messages[1]["model"] == "mock"
        assert messages[1]["citations"][0]["filename"] == "policy.txt"

        sessions = (await env.client.get(f"{API}/chat/sessions", headers=env.headers)).json()
        assert sessions[0]["title"] == "How long do refunds take?"

    async def test_the_document_filter_reaches_retrieval(self, env, searches):
        document = await env.upload()
        session_id = await env.new_session()
        await env.client.post(
            f"{API}/chat/sessions/{session_id}/messages", headers=env.headers,
            json={"message": "Refunds?", "document_ids": [document["id"]]},
        )
        assert searches["calls"][0]["document_ids"] == [uuid.UUID(document["id"])]

    async def test_too_many_documents_in_the_filter_is_422(self, env):
        session_id = await env.new_session()
        response = await env.client.post(
            f"{API}/chat/sessions/{session_id}/messages", headers=env.headers,
            json={"message": "x", "document_ids": [str(uuid.uuid4()) for _ in range(51)]},
        )
        assert response.status_code == 422

    async def test_a_follow_up_is_searched_with_the_rewritten_query(self, env, searches):
        session_id = await env.new_session()
        url = f"{API}/chat/sessions/{session_id}/messages"
        await env.client.post(url, headers=env.headers,
                              json={"message": "How many days of annual leave do staff get?"})
        second = await env.client.post(url, headers=env.headers, json={"message": "and part-timers?"})

        assert second.status_code == 200, second.text
        assert "annual leave" in searches["calls"][1]["query"]
        assert second.json()["search_query"] == searches["calls"][1]["query"]

    async def test_export_as_markdown(self, env, searches):
        document = await env.upload()
        searches["results"].append(_chunk_result(document["id"]))
        session_id = await env.new_session()
        await env.client.post(f"{API}/chat/sessions/{session_id}/messages", headers=env.headers,
                              json={"message": "Refunds?"})

        response = await env.client.get(f"{API}/chat/sessions/{session_id}/export", headers=env.headers)

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/markdown")
        assert 'filename="refunds.md"' in response.headers["content-disposition"]
        assert "## Question\n\nRefunds?" in response.text
        assert "1. policy.txt, page 2" in response.text


class TestStreaming:
    async def test_rag_streams_citations_then_tokens_then_done(self, env, searches):
        document = await env.upload()
        searches["results"].append(_chunk_result(document["id"]))
        session_id = await env.new_session()

        events = await env.stream(session_id, {"message": "How long do refunds take?"})

        names = [name for name, _ in events]
        assert names[0] == "start" and names[1] == "query" and names[2] == "citations"
        assert names[-1] == "done"
        assert names.count("token") > 3, "the answer must arrive in pieces"
        streamed = "".join(data["text"] for name, data in events if name == "token")
        done = events[-1][1]
        assert done["assistant_message"]["content"] == streamed.strip()
        assert done["mode"] == "rag" and done["model"] == "mock"

        assert await env.count(ChatMessage) == 2

    async def test_agent_streams_steps_live_and_saves_them(self, env, monkeypatch):
        document = await env.upload()
        chunk = {**_chunk_result(document["id"]), "number": 4}

        async def fake_run_agent(**kwargs):
            on_step = kwargs["on_step"]
            on_step({"tool": "list_documents", "args": {}, "summary": "Listed 1 document"})
            on_step({"tool": "search_documents", "args": {"query": "refunds"},
                     "summary": "Found 1 excerpt from 1 document"})
            return {
                "answer": "Thirty days [4].", "tokens_used": 12, "prompt_tokens": 9,
                "completion_tokens": 3, "latency": 0.2, "model": "agent-test",
                "citations_chunks": [chunk],
                "steps": [
                    {"tool": "list_documents", "args": {}, "summary": "Listed 1 document"},
                    {"tool": "search_documents", "args": {"query": "refunds"},
                     "summary": "Found 1 excerpt from 1 document"},
                ],
            }

        monkeypatch.setattr(chat_module, "run_agent", fake_run_agent)
        session_id = await env.new_session()

        events = await env.stream(session_id, {"message": "Refunds?", "mode": "agent"})

        names = [name for name, _ in events]
        assert names[:3] == ["start", "step", "step"]
        assert names.index("citations") > names.index("step")
        assert events[-1][0] == "done"
        assert [c["number"] for c in events[-1][1]["citations"]] == [4]

        messages = (await env.client.get(f"{API}/chat/sessions/{session_id}/messages",
                                         headers=env.headers)).json()
        saved = messages[1]
        assert saved["mode"] == "agent" and saved["model"] == "agent-test"
        assert [s["tool"] for s in saved["steps"]] == ["list_documents", "search_documents"]

    async def test_a_failure_mid_stream_is_an_error_event_and_saves_nothing(self, env, monkeypatch):
        async def broken_search(**kwargs):
            raise RuntimeError("index offline")

        monkeypatch.setattr(RetrievalService, "search", staticmethod(broken_search))
        session_id = await env.new_session()

        events = await env.stream(session_id, {"message": "Refunds?"})

        assert events[-1][0] == "error"
        assert await env.count(ChatMessage) == 0

    async def test_someone_elses_session_is_refused_before_streaming(self, env):
        session_id = await env.new_session()
        other = await env.foreign_account()
        response = await env.client.post(
            f"{API}/chat/sessions/{session_id}/messages/stream", headers=other,
            json={"message": "hi"},
        )
        assert response.status_code == 404


class TestFeedback:
    async def test_feedback_is_stored_on_the_answer(self, env, searches):
        session_id = await env.new_session()
        answer = (await env.client.post(f"{API}/chat/sessions/{session_id}/messages",
                                        headers=env.headers, json={"message": "Q?"})).json()
        user_url = f"{API}/chat/messages/{answer['user_message']['id']}/feedback"
        assert (await env.client.post(user_url, headers=env.headers, json={"rating": 1})).status_code == 404
        url = f"{API}/chat/messages/{answer['assistant_message']['id']}/feedback"
        response = await env.client.post(url, headers=env.headers, json={"rating": -1, "comment": "wrong page"})
        assert response.status_code == 201
        async with env.factory() as session:
            feedback = (await session.execute(select(Feedback))).scalar_one()
            assert (feedback.rating, feedback.comment) == (-1, "wrong page")

    async def test_other_accounts_cannot_rate_the_answer(self, env, searches):
        session_id = await env.new_session()
        answer = (await env.client.post(f"{API}/chat/sessions/{session_id}/messages",
                                        headers=env.headers, json={"message": "Q?"})).json()
        response = await env.client.post(f"{API}/chat/messages/{answer['assistant_message']['id']}/feedback",
                                         headers=await env.foreign_account(), json={"rating": 1})
        assert response.status_code == 404
        assert await env.count(Feedback) == 0


async def _embed_chunks(env, chunk_ids, model=None):
    rng = np.random.default_rng(2)
    async with env.factory() as session:
        for chunk_id in chunk_ids:
            session.add(ChunkEmbedding(
                chunk_id=uuid.UUID(chunk_id),
                embedding=rng.normal(size=settings.EMBEDDING_DIMENSION).tolist(),
                model_name=model or EmbeddingService.current_model_name(),
            ))
        await session.commit()


class TestEmbeddingMap:
    async def test_points_with_document_ids(self, env):
        document = await env.upload()
        chunks = await env.add_chunks(document["id"], 5)
        await _embed_chunks(env, chunks)
        await _embed_chunks(env, chunks[:2], model="some-old-model")  # ignored

        response = await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}/embedding-map", headers=env.headers)
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["total"] == 5 and body["truncated"] is False
        assert {p["chunk_id"] for p in body["points"]} == set(chunks)
        point = body["points"][0]
        assert point["document_id"] == document["id"]
        assert point["filename"] == "policy.txt"
        assert point["snippet"].startswith("Chunk number")
        assert all(-1 <= p[axis] <= 1 for p in body["points"] for axis in "xyz")

    async def test_the_cap(self, env, monkeypatch):
        monkeypatch.setattr(embedding_map, "MAX_POINTS", 3)
        document = await env.upload()
        await _embed_chunks(env, await env.add_chunks(document["id"], 5))
        body = (await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}/embedding-map", headers=env.headers)).json()
        assert len(body["points"]) == 3 and body["total"] == 5 and body["truncated"] is True

    async def test_an_empty_repository_has_no_points(self, env):
        response = await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}/embedding-map", headers=env.headers)
        assert response.status_code == 200
        assert response.json()["points"] == []

    async def test_another_organizations_documents_repository_is_not_found(self, env):
        other = await env.foreign_account()
        response = await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}/embedding-map", headers=other)
        assert response.status_code == 404

    async def test_needs_a_login(self, env):
        response = await env.client.get(f"{API}/documents_repositories/{env.documents_repository_id}/embedding-map")
        assert response.status_code == 401
