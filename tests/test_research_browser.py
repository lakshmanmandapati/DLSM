"""Opt-in Chrome test of the built React interface against the real research API."""

import asyncio
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
from threading import Event, Thread
import time

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import pytest
import uvicorn

from document_agent.api import app
from document_agent.processing import llm_client, research_plan
from document_agent.processing.research_plan import ResearchBudget
from test_answer_intelligence import _fact, _labeled_extraction, workspace
from test_research_api import api_workspace, fake_principal
from test_research_execution import cell, library, provider, quote, record, response, understanding


@pytest.mark.skipif(os.getenv("RUN_RESEARCH_BROWSER_TESTS") != "1", reason="opt-in local synthetic Chrome test")
def test_react_research_in_chrome(api_workspace, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    frontend = root / "frontend-react"
    dist = frontend / "dist"
    assert (dist / "index.html").is_file(), "Build the React frontend first."
    test_site = FastAPI()
    mode = "idle"
    released = Event()
    expired = Event()
    lose_acknowledgement = Event()
    hold_result = Event()
    result_ready = Event()
    result_released = Event()
    budget = ResearchBudget(documents_per_batch=1, max_results=1)
    monkeypatch.setattr(research_plan, "ResearchBudget", lambda: budget)
    initial_model = api_workspace.provider.respond

    def request(model, **kwargs):
        schema = kwargs["schema_name"]
        if schema == "query_understanding":
            if mode == "failure":
                raise llm_client.LLMTimeoutError("Private synthetic provider error")
            if mode == "slow":
                assert released.wait(18), "Browser did not release its synthetic model request."
            return initial_model(model, **kwargs)
        if mode == "conflict":
            if schema == "research_extraction":
                sources = kwargs["data"]["sources"]
                return response(model, [
                    record(quote(source["source_id"], source["text"]), cell(
                        1, source["text"].split(": ")[-1][:-1], quote(source["source_id"], source["text"]),
                    )) for source in sources
                ])
            if schema == "answer_associations":
                return model.model_validate_json(json.dumps({"items": [
                    {"reference": item["reference"], "verdict": "supported", "shared_literal": "Asset A"}
                    for item in kwargs["data"]["items"]
                ]}))
        return _labeled_extraction(model, **kwargs)

    api_workspace.provider.respond = request

    @test_site.middleware("http")
    async def network_conditions(request: Request, call_next):
        path = request.url.path
        if path == "/api/documents/research" and request.method == "POST" and lose_acknowledgement.is_set():
            lose_acknowledgement.clear()
            accepted = await call_next(request)
            assert accepted.status_code == 202
            async for _ in accepted.body_iterator:
                pass
            return JSONResponse({"detail": "The synthetic network dropped the acknowledgement."}, status_code=503)
        if path.endswith("/results") and hold_result.is_set():
            hold_result.clear()
            result = await call_next(request)
            result_ready.set()
            await asyncio.to_thread(result_released.wait, 12)
            return result
        return await call_next(request)

    @test_site.post("/_test/scenario/{name}", status_code=204)
    def scenario(name: str) -> Response:
        nonlocal mode
        if name == "release":
            released.set()
            return Response(status_code=204)
        if name == "expired":
            expired.set()
            return Response(status_code=204)
        if name == "delay-result":
            hold_result.set()
            return Response(status_code=204)
        if name == "result-ready":
            return Response(status_code=204 if result_ready.is_set() else 409)
        if name == "send-result":
            result_released.set()
            return Response(status_code=204)
        mode = name
        api_workspace.library.owners.clear()
        api_workspace.intent = _fact()
        if name == "aggregate":
            lose_acknowledgement.set()
            api_workspace.intent = understanding()
            api_workspace.library.data = {
                (1, 11): (["🚀\nAsset A | Amount: USD 9007199254740993.01."], "Historical register.txt"),
                (2, 12): (["Asset B | Amount: USD 0.20."], "Second register.txt"),
                (3, 13): (["Asset C | Amount: USD 0.40."], "Third register.txt"),
            }
        elif name == "clarification":
            api_workspace.intent = _fact().model_copy(update={"ambiguities": ("Which register should be used?",)})
        elif name == "insufficient":
            api_workspace.library.data = {}
        elif name == "conflict":
            api_workspace.intent = _fact().model_copy(update={"completeness": "exhaustive"})
            api_workspace.library.data = {
                (1, 11): (["Asset A | Amount: USD 0.10.", "Asset A | Amount: USD 0.20."], "Conflicting register.txt"),
            }
        elif name == "slow":
            released.clear()
        return Response(status_code=204)

    def principal(authorization: str | None = Header(default=None)):
        if expired.is_set():
            raise HTTPException(401, "Synthetic session expired.")
        return fake_principal(authorization)

    for dependency, override in list(app.dependency_overrides.items()):
        if override is fake_principal:
            monkeypatch.setitem(app.dependency_overrides, dependency, principal)

    @test_site.post("/api/auth/login")
    def login():
        return {"access_token": "test-owner", "token_type": "bearer", "expires_at": "2099-01-01T00:00:00Z"}

    @test_site.get("/api/auth/me")
    def me(authorization: str | None = Header(default=None)):
        account = principal(authorization)
        return {"id": account.user.id, "username": account.user.username, "created_at": datetime.now(timezone.utc)}

    @test_site.get("/api/documents")
    def documents(authorization: str | None = Header(default=None)):
        assert principal(authorization).user.id == 7
        return []

    test_site.mount("/api", app)
    test_site.mount("/assets", StaticFiles(directory=dist / "assets"))

    @test_site.get("/{path:path}", response_class=Response)
    def react_entry(path: str):
        return Response((dist / "index.html").read_bytes(), media_type="text/html")

    with closing(socket.socket()) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(test_site, log_level="warning"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and time.monotonic() < deadline:
                time.sleep(0.02)
            assert server.started
            outcome = subprocess.run(
                ["node", str(frontend / "tests" / "research-browser.mjs"), origin],
                capture_output=True, text=True, check=False, timeout=100,
            )
            assert outcome.returncode == 0, outcome.stdout + outcome.stderr
            print(outcome.stdout.strip())
        finally:
            released.set()
            result_released.set()
            server.should_exit = True
            thread.join(8)
