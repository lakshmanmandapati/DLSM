# ruff: noqa: F811  -- the harness fixtures are imported, then requested by name.
import asyncio
import datetime
import uuid

import pytest
from sqlalchemy import select

from app.core.config import settings
from app.models import ChatMessage, ChatSession
from app.models import ShareLink
from app.services import confidence, sharing
from app.services.agent import run_agent
from app.services.llm import NOT_FOUND_ANSWER

from tests.test_product_api import (  # noqa: F401
    API,
    _chunk_result,
    env,
    fast_password_hashing,
    no_rate_limits,
    queued,
    searches,
    store_dir,
)


def cite(number, score=0.8, document_id="doc-1"):
    return {"number": number, "score": score, "document_id": document_id, "filename": "a.pdf"}


class TestConfidence:
    def test_strong_and_well_cited_is_high(self):
        answer = "Refunds take thirty days [1]. Store credit is offered after that [2]."
        verdict = confidence.assess(answer, [cite(1, 0.82), cite(2, 0.7, "doc-2")], model="m")
        assert verdict["level"] == "high"
        codes = [r["code"] for r in verdict["reasons"]]
        assert "strong_match" in codes and "well_cited" in codes and "multiple_sources" in codes

    def test_weak_matches_and_no_markers_is_low(self):
        verdict = confidence.assess(
            "Refunds probably take a month or so in most cases.", [cite(1, 0.2)], model="m"
        )
        assert verdict["level"] == "low"
        assert {"weak_match", "few_citations"} <= {r["code"] for r in verdict["reasons"]}

    def test_invented_citation_numbers_are_penalised(self):
        good = confidence.assess("Refunds take thirty days here [1].", [cite(1, 0.7)], model="m")
        bad = confidence.assess("Refunds take thirty days here [1] [7].", [cite(1, 0.7)], model="m")
        assert bad["score"] < good["score"]
        assert any(r["code"] == "invented_citations" for r in bad["reasons"])

    def test_not_found_error_and_no_sources_are_low(self):
        assert confidence.assess(NOT_FOUND_ANSWER, [cite(1)], model="m")["level"] == "low"
        assert confidence.assess("x [1]", [cite(1)], model="error")["reasons"][0]["code"] == "model_error"
        assert confidence.assess("Some answer here.", [], model="m")["reasons"][0]["code"] == "no_sources"

    def test_demo_mode_is_never_high(self):
        verdict = confidence.assess("Refunds take thirty days [1].", [cite(1, 0.95)], model="mock")
        assert verdict["level"] != "high"
        assert any(r["code"] == "demo_mode" for r in verdict["reasons"])

    def test_tables_and_charts_are_not_uncited_claims(self):
        answer = (
            "Refund rates by quarter are shown below [1].\n\n"
            "| Quarter | Rate |\n|---|---|\n| Q1 | 12 [1] |\n\n"
            '```chart\n{"type": "bar", "labels": ["Q1"], "series": [{"name": "r", "values": [12]}]}\n```'
        )
        verdict = confidence.assess(answer, [cite(1, 0.8)], model="m")
        assert verdict["coverage"] == 1.0

    def test_unicode_citation_markers_are_counted(self):
        verdict = confidence.assess(
            "Description of the line item: CN.555S.070【2】",
            [cite(2, 0.56)], model="m",
        )
        assert verdict["coverage"] == 1.0

    def test_citations_in_markdown_table_rows_cover_the_row_claim(self):
        answer = (
            "| Description | HSN/SAC |\n|---|---|\n"
            "| Jaal | 84829900 [[3](http://localhost/source)] |\n"
            "\nThis is the sole line item listed on the invoice [3]."
        )
        verdict = confidence.assess(answer, [cite(3, 0.53)], model="m")
        assert verdict["coverage"] == 1.0

    def test_citation_at_end_of_multiline_bullet_covers_the_bullet(self):
        answer = (
            "- **Line 1** – Description: CN.555S.070\\\n"
            "  HSN/SAC: 84829900\\\n"
            "  Quantity: 1,000 Nos.\\\n"
            "  Rate: 141.65 [[3](http://localhost/source)]"
        )
        verdict = confidence.assess(answer, [cite(3, 0.56)], model="m")
        assert verdict["coverage"] == 1.0

    @pytest.mark.parametrize("answer", [
        "- The invoice total is $100 [1]. Payment is due on Friday.",
        "- The invoice total is $100. [1] Payment is due on Friday.",
        "**Payment is due on Friday.**\n\nThe invoice total is $100 [1].",
        "**Payment is due on Friday**\n\nThe invoice total is $100 [1].",
        "| Item | Amount |\n|---|---|\n| First | 100 [1] |\n| Second | 200 |",
    ])
    def test_separate_claims_require_separate_citations(self, answer):
        verdict = confidence.assess(answer, [cite(1, 0.8)], model="m")
        assert verdict["coverage"] == 0.5
        assert verdict["level"] != "high"

    def test_high_similarity_cannot_hide_missing_citations(self):
        verdict = confidence.assess(
            "- The invoice total is $100 [1, 2]. Payment is due on Friday.",
            [cite(1, 0.98), cite(2, 0.98, "doc-2")], model="m",
        )
        assert verdict["coverage"] == 0.5
        assert verdict["level"] == "medium"

    def test_read_sections_without_scores_are_neutral(self):
        verdict = confidence.assess("The policy covers all staff [1].", [cite(1, 0.0)], model="m")
        assert verdict["retrieval"] == 0.5
        assert any(r["code"] == "read_sections" for r in verdict["reasons"])


def _streaming_model():
    """First response: some text, THEN a tool call (so the text was not the"""
    models_function = pytest.importorskip("pydantic_ai.models.function")
    messages_mod = pytest.importorskip("pydantic_ai.messages")

    def returned(messages):
        return sum(
            1 for m in messages for p in getattr(m, "parts", [])
            if isinstance(p, messages_mod.ToolReturnPart)
        )

    async def stream(messages, info):
        if returned(messages) == 0:
            yield "Let me look that up. "
            yield {0: models_function.DeltaToolCall(
                name="search_documents", json_args='{"query": "refunds"}', tool_call_id="c1")}
        else:
            for piece in ["Refunds take ", "thirty days ", "[1]."]:
                yield piece

    def respond(messages, info):  # pragma: no cover - only the stream is used
        raise AssertionError("expected a streaming request")

    return models_function.FunctionModel(respond, stream_function=stream)


class TestAgentStreaming:
    async def test_accepted_answer_streams_after_checks_with_sources_first(self, monkeypatch):
        pytest.importorskip("pydantic_ai")
        from app.services.retrieval import RetrievalService

        found = {"chunk_id": uuid.uuid4(), "document_id": uuid.uuid4(), "filename": "p.pdf",
                 "page_number": 1, "chunk_index": 0, "content": "Thirty days.", "score": 0.9,
                 "meta_data": {}}

        async def search(**kwargs):
            return [found]

        monkeypatch.setattr(RetrievalService, "search", staticmethod(search))
        monkeypatch.setattr(settings, "AGENT_MAX_STEPS", 4)
        events = []
        result = await run_agent(
            db=None, question="Refunds?", org_id=uuid.uuid4(), documents_repository_id=uuid.uuid4(),
            model=_streaming_model(),
            on_step=lambda s: events.append(("step", s["tool"])),
            on_token=lambda t: events.append(("token", t)),
            on_reset=lambda: events.append(("reset", None)),
            on_citations=lambda c: events.append(("citations", len(c))),
        )
        kinds = [k for k, _ in events]
        assert "reset" not in kinds
        assert events[:3] == [("step", "search_documents"), ("step", "check_answer"), ("citations", 1)]
        final = "".join(v for k, v in events if k == "token")
        assert final == result["answer"] == "Refunds take thirty days [1]."
        first_token = kinds.index("token")
        assert kinds[first_token - 1] == "citations"

    async def test_closing_the_stream_cancels_the_active_agent(self, monkeypatch):
        from app.api.v1 import chat

        stopped = asyncio.Event()

        async def waiting_agent(*, on_step, **kwargs):
            try:
                on_step({"tool": "search_documents", "summary": "Searching"})
                await asyncio.Event().wait()
            finally:
                stopped.set()

        monkeypatch.setattr(chat, "run_agent", waiting_agent)
        events = chat._agent_events(stream=True)
        assert (await anext(events))[0] == "step"
        await events.aclose()
        assert stopped.is_set()

    async def test_without_a_listener_nothing_streams(self, monkeypatch):
        """The plain JSON endpoint passes no on_token: a non-streaming run."""
        pytest.importorskip("pydantic_ai")
        models_function = pytest.importorskip("pydantic_ai.models.function")
        messages_mod = pytest.importorskip("pydantic_ai.messages")
        model = models_function.FunctionModel(
            lambda m, i: messages_mod.ModelResponse(parts=[messages_mod.TextPart(content=NOT_FOUND_ANSWER)])
        )
        result = await run_agent(db=None, question="Hi", org_id=uuid.uuid4(),
                                 documents_repository_id=uuid.uuid4(), model=model)
        assert result["answer"] == NOT_FOUND_ANSWER


async def _answer(env, searches):
    document = await env.upload()
    searches["results"].append(_chunk_result(document["id"]))
    session_id = await env.new_session()
    response = await env.client.post(f"{API}/chat/sessions/{session_id}/messages",
                                     headers=env.headers, json={"message": "Refunds?"})
    assert response.status_code == 200, response.text
    return session_id, response.json()


class TestSharing:
    async def test_answers_carry_a_confidence_verdict(self, env, searches):
        _, body = await _answer(env, searches)
        assert body["confidence"]["level"] in ("high", "medium", "low")
        assert body["assistant_message"]["confidence"] == body["confidence"]

    async def test_share_an_answer_publicly(self, env, searches):
        session_id, body = await _answer(env, searches)
        message_id = body["assistant_message"]["id"]
        created = await env.client.post(f"{API}/shares", headers=env.headers,
                                         json={"kind": "message", "target_id": message_id})
        assert created.status_code == 201, created.text
        token = created.json()["token"]
        assert created.json()["path"] == f"/share/{token}"

        async with env.factory() as session:
            link = (await session.execute(select(ShareLink))).scalar_one()
            assert link.token_hash == sharing.token_hash(token) and token not in link.token_hash

        public = await env.client.get(f"{API}/public/shares/{token}")
        assert public.status_code == 200
        assert public.headers["cache-control"] == "no-store"
        assert public.headers["referrer-policy"] == "no-referrer"
        view = public.json()
        assert [m["role"] for m in view["messages"]] == ["user", "assistant"]
        text = public.text
        for secret in (message_id, session_id, "@example.com", "chunk_id", "document_id", "org_id"):
            assert secret not in text

        listed = (await env.client.get(f"{API}/shares", headers=env.headers)).json()
        assert listed[0]["view_count"] == 1 and "token" not in listed[0]
        assert "share.create" in await env.audit_actions()

    async def test_revoked_expired_and_deleted_are_all_404(self, env, searches):
        session_id, _ = await _answer(env, searches)
        make = lambda: env.client.post(f"{API}/shares", headers=env.headers,  # noqa: E731
                                       json={"kind": "session", "target_id": session_id})
        revoked = (await make()).json()
        assert (await env.client.delete(f"{API}/shares/{revoked['id']}", headers=env.headers)).status_code == 204
        assert (await env.client.get(f"{API}/public/shares/{revoked['token']}")).status_code == 404
        assert "share.revoke" in await env.audit_actions()

        expired = (await make()).json()
        async with env.factory() as session:
            link = await session.get(ShareLink, uuid.UUID(expired["id"]))
            link.expires_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=1)
            await session.commit()
        assert (await env.client.get(f"{API}/public/shares/{expired['token']}")).status_code == 404

        live = (await make()).json()
        assert (await env.client.get(f"{API}/public/shares/{live['token']}")).status_code == 200
        await env.client.delete(f"{API}/chat/sessions/{session_id}", headers=env.headers)
        assert (await env.client.get(f"{API}/public/shares/{live['token']}")).status_code == 404
        assert (await env.client.get(f"{API}/public/shares/dms_nonsense")).status_code == 404

    async def test_only_the_owner_shares_a_conversation(self, env, searches):
        session_id, body = await _answer(env, searches)
        other = await env.foreign_account()
        for kind, target in (("session", session_id), ("message", body["assistant_message"]["id"]),
                             ("documents_repository", env.documents_repository_id)):
            response = await env.client.post(f"{API}/shares", headers=other,
                                              json={"kind": kind, "target_id": target})
            assert response.status_code == 404, kind

    async def test_shared_repositories_show_only_public_document_metadata(self, env):
        document = await env.upload()
        await env.set_document(document["id"], status="completed")
        created = await env.client.post(f"{API}/shares", headers=env.headers,
                                         json={"kind": "documents_repository", "target_id": env.documents_repository_id,
                                               "expires_in_days": 7})
        assert created.status_code == 201 and created.json()["expires_at"]
        view = (await env.client.get(f"{API}/public/shares/{created.json()['token']}")).json()
        assert view["title"] == "Handbooks"
        assert [d["filename"] for d in view["documents"]] == ["policy.txt"]
        assert document["id"] not in str(view)

    async def test_the_shared_message_must_be_an_answer(self, env, searches):
        _, body = await _answer(env, searches)
        response = await env.client.post(f"{API}/shares", headers=env.headers,
                                          json={"kind": "message", "target_id": body["user_message"]["id"]})
        assert response.status_code == 404

    async def test_deleting_the_target_removes_its_links(self, env, searches):
        session_id, _ = await _answer(env, searches)
        await env.client.post(f"{API}/shares", headers=env.headers,
                              json={"kind": "session", "target_id": session_id})
        await env.client.delete(f"{API}/chat/sessions/{session_id}", headers=env.headers)
        assert await env.count(ShareLink) == 0
        assert await env.count(ChatSession) == 0 and await env.count(ChatMessage) == 0


def test_tokens_are_long_random_and_keyed():
    first, second = sharing.new_token(), sharing.new_token()
    assert first != second and first.startswith("dms_") and len(first) > 40
    assert sharing.token_hash(first) != sharing.token_hash(second)
    assert len(sharing.token_hash(first)) == 64
