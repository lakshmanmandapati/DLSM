import asyncio
import uuid

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app.core.config import settings
from app.db.session import SessionLocal
from app.main import app
from app.models import Organization
from tests.conftest import database_available

_available, _reason = database_available()
pytestmark = pytest.mark.skipif(not _available, reason=f"Tier 2: {_reason or 'no database'}")

API = settings.API_V1_STR


@pytest_asyncio.fixture
async def client():
    """An HTTP client wired straight into the ASGI app."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as ac:
        yield ac


@pytest_asyncio.fixture
async def account(client, monkeypatch):
    """A registered, signed-in user."""
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    suffix = uuid.uuid4().hex[:12]
    username = f"user-{suffix}"
    password = "a-perfectly-fine-password"

    response = await client.post(
        f"{API}/auth/signup",
        json={
            "username": username,
            "password": password,
            "confirm_password": password,
        },
    )
    assert response.status_code == 201, response.text
    user = response.json()

    login = await client.post(
        f"{API}/auth/login",
        data={"username": username, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert login.status_code == 200, login.text
    tokens = login.json()

    yield {
        "username": username,
        "password": password,
        "user": user,
        "tokens": tokens,
        "headers": {"Authorization": f"Bearer {tokens['access_token']}"},
    }

    async with SessionLocal() as session:
        await session.execute(delete(Organization).where(Organization.id == uuid.UUID(user["org_id"])))
        await session.commit()


class TestHealth:
    async def test_the_root_responds(self, client):
        assert (await client.get("/")).status_code == 200

    async def test_the_health_endpoint_responds(self, client):
        response = await client.get(f"{API}/health")
        assert response.status_code == 200
        assert isinstance(response.json(), dict)


async def test_removed_compare_route_is_unavailable(client):
    assert (await client.post(f"{API}/compare", json={})).status_code == 404
    openapi = (await client.get(f"{API}/openapi.json")).json()
    assert f"{API}/compare" not in openapi["paths"]


async def test_removed_prompt_library_routes_are_unavailable(client):
    collection = f"{API}/prompts"
    template = f"{collection}/{uuid.uuid4()}"
    assert (await client.get(collection)).status_code == 404
    assert (await client.post(collection, json={})).status_code == 404
    assert (await client.patch(template, json={})).status_code == 404
    assert (await client.delete(template)).status_code == 404
    openapi = (await client.get(f"{API}/openapi.json")).json()
    assert not any(path.startswith(collection) for path in openapi["paths"])


class TestSignup:
    async def test_it_returns_201_and_no_password(self, account):
        """201 Created, not 200. And `response_model=UserOut` is what guarantees"""
        body = account["user"]

        assert "id" in body and "org_id" in body
        assert not any("password" in key.lower() for key in body)
        assert "$2b$" not in str(body)

    async def test_it_creates_the_organisation_too(self, account):
        """A user cannot exist without a tenant, which is what makes org_id"""
        assert account["user"]["org_id"]

    async def test_a_second_account_is_refused(self, client, account):
        response = await client.post(
            f"{API}/auth/signup",
            json={"username": "second", "password": "another-password", "confirm_password": "another-password"},
        )
        assert response.status_code == 403

    async def test_two_setup_requests_create_only_one_account(self, client, monkeypatch):
        monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
        password = "a-perfectly-fine-password"
        users = [f"setup-{uuid.uuid4().hex[:12]}" for _ in range(2)]
        responses = await asyncio.gather(*(
            client.post(f"{API}/auth/signup", json={
                "username": username, "password": password, "confirm_password": password,
            }) for username in users
        ))
        try:
            assert sorted(response.status_code for response in responses) == [201, 403]
        finally:
            async with SessionLocal() as session:
                for response in responses:
                    if response.status_code == 201:
                        await session.execute(delete(Organization).where(
                            Organization.id == uuid.UUID(response.json()["org_id"])
                        ))
                await session.commit()

    @pytest.mark.parametrize(
        "payload",
        [
            {"username": "bad@name", "password": "x" * 12, "confirm_password": "x" * 12},
            {"username": "valid", "confirm_password": "x" * 12},
            {"username": "valid", "password": "x" * 12},
            {"password": "x" * 12, "confirm_password": "x" * 12},
            {},
        ],
    )
    async def test_a_malformed_body_is_422(self, client, payload):
        """Refused by the schema before the handler runs -- which is why no"""
        assert (await client.post(f"{API}/auth/signup", json=payload)).status_code == 422


class TestLogin:
    async def test_correct_credentials_return_both_tokens(self, account):
        tokens = account["tokens"]

        assert tokens["access_token"]
        assert tokens["refresh_token"]
        assert tokens["token_type"] == "bearer"

    async def test_a_wrong_password_is_refused(self, client, account):
        response = await client.post(
            f"{API}/auth/login",
            data={"username": account["username"], "password": "definitely-wrong"},
        )

        assert response.status_code in (400, 401)

    async def test_an_unknown_username_is_refused(self, client):
        response = await client.post(
            f"{API}/auth/login",
            data={"username": f"nobody-{uuid.uuid4().hex}@example.com", "password": "whatever"},
        )

        assert response.status_code in (400, 401)

    async def test_the_error_does_not_reveal_which_half_was_wrong(self, client, account):
        """Both failures must look alike. Distinguishing them turns the login form"""
        wrong_password = await client.post(
            f"{API}/auth/login",
            data={"username": account["username"], "password": "definitely-wrong"},
        )
        unknown_user = await client.post(
            f"{API}/auth/login",
            data={"username": f"nobody-{uuid.uuid4().hex}@example.com", "password": "whatever"},
        )

        assert wrong_password.status_code == unknown_user.status_code
        assert wrong_password.json() == unknown_user.json()


class TestRefresh:
    async def test_a_refresh_token_yields_a_new_access_token(self, client, account):
        response = await client.post(
            f"{API}/auth/refresh", json={"refresh_token": account["tokens"]["refresh_token"]}
        )

        assert response.status_code == 200
        assert response.json()["access_token"]

    async def test_an_access_token_is_not_accepted_as_a_refresh_token(self, client, account):
        """The `type` claim, enforced. Without this check a 30-minute credential"""
        response = await client.post(
            f"{API}/auth/refresh", json={"refresh_token": account["tokens"]["access_token"]}
        )

        assert response.status_code in (400, 401, 422)

    async def test_a_garbage_token_is_refused(self, client):
        response = await client.post(
            f"{API}/auth/refresh", json={"refresh_token": "not.a.real.token"}
        )

        assert response.status_code in (400, 401, 422)


PROTECTED = [
    ("GET", f"{API}/users/me"),
    ("GET", f"{API}/documents_repositories/"),
    ("POST", f"{API}/documents_repositories/"),
    ("GET", f"{API}/documents/"),
    ("POST", f"{API}/search/"),
    ("GET", f"{API}/chat/sessions"),
    ("POST", f"{API}/chat/sessions"),
]


class TestAuthenticationIsRequired:
    """The property no unit test can see: that the dependency is actually attached"""

    @pytest.mark.parametrize("method,path", PROTECTED)
    async def test_no_token_is_rejected(self, client, method, path):
        response = await client.request(method, path, json={})
        assert response.status_code in (401, 403), f"{method} {path} answered {response.status_code}"

    @pytest.mark.parametrize("method,path", PROTECTED)
    async def test_a_garbage_token_is_rejected(self, client, method, path):
        response = await client.request(
            method, path, json={}, headers={"Authorization": "Bearer not-a-real-token"}
        )
        assert response.status_code in (401, 403)

    async def test_a_token_signed_with_the_wrong_key_is_rejected(self, client):
        """The signature is the entire trust model. This is the test that says so."""
        import jwt

        forged = jwt.encode(
            {"sub": str(uuid.uuid4()), "type": "access"},
            "not-the-real-secret-key",
            algorithm=settings.ALGORITHM,
        )

        response = await client.get(
            f"{API}/users/me", headers={"Authorization": f"Bearer {forged}"}
        )

        assert response.status_code in (401, 403)

    async def test_a_valid_token_is_accepted(self, client, account):
        """The other half: the guard must let the right person through."""
        response = await client.get(f"{API}/users/me", headers=account["headers"])

        assert response.status_code == 200
        assert response.json()["username"] == account["username"]


class TestDocumentsRepositories:
    async def test_a_new_account_has_no_documents_repositories(self, client, account):
        response = await client.get(f"{API}/documents_repositories/", headers=account["headers"])

        assert response.status_code == 200
        assert response.json() == []

    async def test_a_documents_repository_can_be_created_and_listed(self, client, account):
        created = await client.post(
            f"{API}/documents_repositories/", headers=account["headers"], json={"name": "HR Handbook"}
        )
        assert created.status_code == 201, created.text

        listed = await client.get(f"{API}/documents_repositories/", headers=account["headers"])
        assert [p["name"] for p in listed.json()] == ["HR Handbook"]

    async def test_a_nameless_documents_repository_is_422(self, client, account):
        response = await client.post(f"{API}/documents_repositories/", headers=account["headers"], json={})
        assert response.status_code == 422


class TestSearchEndpoint:
    async def test_an_empty_query_is_422(self, client, account, use_mock_providers):
        response = await client.post(
            f"{API}/search/", headers=account["headers"], json={"query": ""}
        )
        assert response.status_code == 422

    @pytest.mark.parametrize("top_k", [0, -1, 999])
    async def test_out_of_range_top_k_is_422(self, client, account, top_k, use_mock_providers):
        response = await client.post(
            f"{API}/search/", headers=account["headers"], json={"query": "anything", "top_k": top_k}
        )
        assert response.status_code == 422

    async def test_a_malformed_uuid_is_422(self, client, account, use_mock_providers):
        """Refused by the schema, so a bad id never reaches a query. Nothing is"""
        response = await client.post(
            f"{API}/search/",
            headers=account["headers"],
            json={"query": "anything", "documents_repository_id": "not-a-uuid"},
        )
        assert response.status_code == 422

    async def test_searching_an_empty_corpus_returns_no_results(
        self, client, account, use_mock_providers
    ):
        """An account with no documents gets an empty result, not an error."""
        response = await client.post(
            f"{API}/search/", headers=account["headers"], json={"query": "anything at all"}
        )

        assert response.status_code == 200
        assert response.json()["results"] == []


class TestPathValidation:
    @pytest.mark.parametrize(
        "path",
        [
            f"{API}/chat/sessions/not-a-uuid/messages",
            f"{API}/documents/not-a-uuid/preview",
        ],
    )
    async def test_a_malformed_uuid_in_the_path_is_422(self, client, account, path):
        """Typing the parameter as `uuid.UUID` is what rejects this before any"""
        response = await client.get(path, headers=account["headers"])
        assert response.status_code == 422

    async def test_a_well_formed_but_unknown_id_is_404(self, client, account):
        response = await client.get(
            f"{API}/chat/sessions/{uuid.uuid4()}/messages", headers=account["headers"]
        )
        assert response.status_code == 404


class TestOpenApi:
    SCHEMA_URL = f"{API}/openapi.json"

    async def test_the_schema_is_served(self, client):
        """`/docs` is the first thing most people try, and it loads this."""
        response = await client.get(self.SCHEMA_URL)

        assert response.status_code == 200
        assert "paths" in response.json()

    async def test_the_docs_page_loads(self, client):
        assert (await client.get("/docs")).status_code == 200

    async def test_every_router_is_mounted_under_the_version_prefix(self, client):
        """Guards the URL contract. A router mounted at the wrong prefix breaks"""
        paths = (await client.get(self.SCHEMA_URL)).json()["paths"]

        for expected in (
            f"{API}/auth/login",
            f"{API}/users/me",
            f"{API}/documents_repositories/",
            f"{API}/documents/upload",
            f"{API}/search/",
            f"{API}/chat/sessions",
        ):
            assert expected in paths, f"{expected} is not in the OpenAPI schema"


class TestInlineIngestion:
    """INGESTION_MODE=inline: the API processes uploads itself, with no Celery"""

    async def test_an_upload_is_fully_processed_without_a_worker(
        self, client, account, use_mock_providers, monkeypatch
    ):
        monkeypatch.setattr(settings, "INGESTION_MODE", "inline")
        created = await client.post(
            f"{API}/documents_repositories/", headers=account["headers"], json={"name": "Inline demo"}
        )
        assert created.status_code == 201, created.text
        documents_repository_id = created.json()["id"]

        text = "Refunds are available within thirty days of purchase. " * 40
        response = await client.post(
            f"{API}/documents/upload",
            headers=account["headers"],
            data={"documents_repository_id": documents_repository_id},
            files={"files": ("policy.txt", text.encode(), "text/plain")},
        )

        assert response.status_code == 202, response.text
        assert response.json()[0]["status"] == "pending"

        from app.tasks.ingestion import wait_for_inline_jobs

        await wait_for_inline_jobs()
        listed = await client.get(
            f"{API}/documents/", headers=account["headers"], params={"documents_repository_id": documents_repository_id}
        )
        document = listed.json()[0]
        assert document["status"] == "completed", document
