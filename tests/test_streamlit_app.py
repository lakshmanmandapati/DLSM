"""Streamlit tests for its authenticated API-client workflow."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from streamlit.testing.v1 import AppTest

from document_agent.api_client import (
    APIAuthenticationError,
    APIClientConfigurationError,
    APIClientError,
    DocumentAPIClient,
)
import document_agent.api_client as api_client_module


def _click_button(app: AppTest, label: str) -> None:
    button = next(button for button in app.button if button.label == label)
    button.click()
    app.run()


class FakeDocumentAPIClient:
    accounts: dict[str, str] = {}
    tokens: dict[str, str] = {}
    documents: dict[str, list[dict[str, object]]] = {}
    processing_results: dict[tuple[str, int], dict[str, object]] = {}
    page_results: dict[tuple[str, int], dict[str, object]] = {}
    expired_tokens: set[str] = set()
    next_document_id = 100
    action_document_ids: list[int] = []

    def __init__(self, access_token: str | None = None, **kwargs) -> None:
        self.access_token = access_token

    def register(self, username: str, password: str) -> dict[str, object]:
        normalized = username.strip().lower()
        if normalized in self.accounts:
            raise APIClientError("Username is unavailable.")
        self.accounts[normalized] = password
        self.documents[normalized] = []
        return {"username": normalized}

    def login(self, username: str, password: str) -> dict[str, object]:
        normalized = username.strip().lower()
        if self.accounts.get(normalized) != password:
            raise APIAuthenticationError("Invalid username or password.")
        token = f"test-token-{uuid4().hex}"
        self.tokens[token] = normalized
        return {"access_token": token}

    def logout(self) -> None:
        self._username()
        self.tokens.pop(self.access_token, None)

    def current_account(self) -> dict[str, object]:
        return {"username": self._username()}

    def list_documents(self) -> list[dict[str, object]]:
        return list(self.documents[self._username()])

    def inspect_document(self, document_id: int) -> dict[str, object]:
        self.action_document_ids.append(document_id)
        for document in self.documents[self._username()]:
            if document["id"] == document_id:
                return document
        raise APIClientError(f"No document found with ID {document_id}.")

    def processing_status(self, document_id: int) -> dict[str, object]:
        self.action_document_ids.append(document_id)
        return self.processing_results[(self._username(), document_id)]

    def extracted_pages(
        self,
        document_id: int,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, object]:
        self.action_document_ids.append(document_id)
        result = self.page_results[(self._username(), document_id)]
        return {
            **result,
            "limit": limit,
            "offset": offset,
            "pages": result["pages"][offset : offset + limit],
        }

    def upload(self, filename: str, content: bytes) -> dict[str, object]:
        username = self._username()
        document_id = self.next_document_id
        self.__class__.next_document_id += 1
        document = {
            "id": document_id,
            "owner_document_number": len(self.documents[username]) + 1,
            "name": filename,
            "file_type": Path(filename).suffix[1:].upper(),
            "file_size": len(content),
            "status": "available",
            "imported_at": "2026-01-01T00:00:00+00:00",
            "sha256": "a" * 64,
            "preview": content.decode("utf-8"),
            "preview_message": None,
            "preview_truncated": False,
        }
        self.documents[username].append(document)
        self.processing_results[(username, document_id)] = {
            "document_id": document_id,
            "version_number": 1,
            "status": "pending",
            "attempt_count": 0,
            "created_at": "2026-01-01T00:00:00+00:00",
            "started_at": None,
            "completed_at": None,
            "error_summary": None,
        }
        self.page_results[(username, document_id)] = {
            "document_id": document_id,
            "version_number": 1,
            "total": 0,
            "pages": [],
        }
        return {"message": f"Imported {filename}.", "document": document}

    def _username(self) -> str:
        if self.access_token in self.expired_tokens:
            raise APIAuthenticationError("Session expired.")
        username = self.tokens.get(self.access_token)
        if username is None:
            raise APIAuthenticationError("Please log in again.")
        return username


class StreamlitAppTests(unittest.TestCase):
    def setUp(self) -> None:
        FakeDocumentAPIClient.accounts = {}
        FakeDocumentAPIClient.tokens = {}
        FakeDocumentAPIClient.documents = {}
        FakeDocumentAPIClient.processing_results = {}
        FakeDocumentAPIClient.page_results = {}
        FakeDocumentAPIClient.expired_tokens = set()
        FakeDocumentAPIClient.next_document_id = 100
        FakeDocumentAPIClient.action_document_ids = []

    def _app_path(self) -> str:
        return str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")

    def _login(self, app: AppTest, username: str = "reader") -> None:
        app.text_input[2].set_value(username)
        app.text_input[3].set_value("Stage7 test password!")
        _click_button(app, "Create account")
        self.assertIn("access_token", app.session_state)

    def test_api_client_requires_https_for_remote_hosts(self) -> None:
        self.assertEqual(
            DocumentAPIClient(base_url="https://documents.example.test").base_url,
            "https://documents.example.test",
        )
        for local_url in (
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://[::1]:8000",
        ):
            self.assertEqual(
                DocumentAPIClient(base_url=local_url).base_url,
                local_url,
            )
        with self.assertRaisesRegex(
            APIClientConfigurationError,
            "must use HTTPS for remote hosts",
        ):
            DocumentAPIClient(base_url="http://documents.example.test")

    def test_api_client_uses_authenticated_processing_endpoints(self) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path.endswith("/processing-status"):
                return httpx.Response(
                    200,
                    json={"document_id": 7, "status": "pending"},
                )
            return httpx.Response(
                200,
                json={
                    "document_id": 7,
                    "total": 0,
                    "offset": 10,
                    "limit": 10,
                    "pages": [],
                },
            )

        real_client = httpx.Client

        def mock_http_client(*args, **kwargs):
            return real_client(
                *args,
                transport=httpx.MockTransport(handler),
                **kwargs,
            )

        with patch.object(
            api_client_module.httpx,
            "Client",
            side_effect=mock_http_client,
        ):
            client = DocumentAPIClient(
                "private-session-token",
                base_url="https://api.example.test",
            )
            self.assertEqual(
                client.processing_status(7)["status"],
                "pending",
            )
            self.assertEqual(
                client.extracted_pages(7, limit=10, offset=10)["total"],
                0,
            )

        self.assertEqual(
            [request.url.path for request in requests],
            [
                "/documents/7/processing-status",
                "/documents/7/pages",
            ],
        )
        self.assertEqual(str(requests[1].url.params), "limit=10&offset=10")
        self.assertTrue(
            all(
                request.headers["authorization"]
                == "Bearer private-session-token"
                for request in requests
            )
        )

    def test_streamlit_clears_session_after_real_api_client_401(self) -> None:
        requests: list[httpx.Request] = []
        token = "opaque-stage7-session-token"

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/auth/register":
                return httpx.Response(
                    201,
                    json={
                        "id": 1,
                        "username": "reader",
                        "created_at": "2026-01-01T00:00:00+00:00",
                    },
                )
            if request.url.path == "/auth/login":
                return httpx.Response(
                    200,
                    json={
                        "access_token": token,
                        "token_type": "bearer",
                        "expires_at": "2026-01-01T01:00:00+00:00",
                    },
                )
            if request.url.path == "/auth/me":
                return httpx.Response(
                    401,
                    json={"detail": "Session expired."},
                )
            return httpx.Response(404, json={"detail": "Not found."})

        real_client = httpx.Client

        def mock_http_client(*args, **kwargs):
            return real_client(
                *args,
                transport=httpx.MockTransport(handler),
                **kwargs,
            )

        with patch.dict(
            os.environ,
            {"DOCUMENT_API_BASE_URL": "https://api.example.test"},
        ), patch.object(
            api_client_module.httpx,
            "Client",
            side_effect=mock_http_client,
        ):
            app = AppTest.from_file(self._app_path(), default_timeout=10).run()
            app.text_input[2].set_value("reader")
            app.text_input[3].set_value("Stage7 test password!")
            _click_button(app, "Create account")

        self.assertNotIn("access_token", app.session_state)
        self.assertIn(
            "Your session expired. Please log in again.",
            [message.value for message in app.info],
        )
        self.assertTrue(
            any(
                request.url.path == "/auth/me"
                and request.headers.get("authorization") == f"Bearer {token}"
                for request in requests
            )
        )
        self.assertNotIn(
            token,
            " ".join(
                str(element.value)
                for element in (*app.text, *app.success, *app.info, *app.error)
            ),
        )

    def test_account_can_upload_navigate_and_inspect_own_document(self) -> None:
        with patch.object(
            api_client_module,
            "DocumentAPIClient",
            FakeDocumentAPIClient,
        ):
            app = AppTest.from_file(self._app_path(), default_timeout=10).run()
            self.assertFalse(app.exception)
            self._login(app)

            app.sidebar.radio[0].set_value("Add Document")
            app.run()
            app.file_uploader[0].upload(
                "session.txt",
                b"Private session report",
                "text/plain",
            )
            _click_button(app, "Add document")
            self.assertIn("Imported session.txt.", [message.value for message in app.success])

            app.sidebar.radio[0].set_value("Document Library")
            app.run()
            self.assertIn("session.txt", str(app.dataframe[0].value))
            self.assertIn("Document No.", app.dataframe[0].value.columns)
            self.assertNotIn("id", app.dataframe[0].value.columns)

            app.sidebar.radio[0].set_value("Inspect Document")
            app.run()
            app.number_input[0].set_value(1)
            _click_button(app, "Inspect document")

            self.assertEqual(app.subheader[0].value, "session.txt")
            self.assertEqual(app.number_input[0].label, "Document No.")
            self.assertIn("Private session report", [value.value for value in app.text])
            self.assertIn("**Document No.:** 1", [value.value for value in app.markdown])
            self.assertNotIn("**ID:** 100", [value.value for value in app.markdown])
            self.assertEqual(FakeDocumentAPIClient.action_document_ids, [100, 100, 100])
            self.assertIn("Processing: Pending", [message.value for message in app.info])
            self.assertIn(
                "No extracted pages are available yet.",
                [message.value for message in app.info],
            )
            self.assertFalse(app.exception)

    def test_streamlit_displays_processing_states_and_extracted_pages(self) -> None:
        with patch.object(
            api_client_module,
            "DocumentAPIClient",
            FakeDocumentAPIClient,
        ):
            app = AppTest.from_file(self._app_path(), default_timeout=10).run()
            self._login(app)
            app.sidebar.radio[0].set_value("Add Document")
            app.run()
            app.file_uploader[0].upload(
                "completed.txt",
                b"processed source",
                "text/plain",
            )
            _click_button(app, "Add document")

            document_id = int(FakeDocumentAPIClient.documents["reader"][0]["id"])
            FakeDocumentAPIClient.processing_results[("reader", document_id)].update(
                {
                    "status": "failed",
                    "attempt_count": 3,
                    "error_summary": "Processing failed after the configured retry limit.",
                }
            )
            FakeDocumentAPIClient.page_results[("reader", document_id)].update(
                {
                    "total": 2,
                    "pages": [
                        {
                            "page_number": 1,
                            "extracted_text": "Visible extracted page text",
                            "status": "extracted",
                            "error_summary": None,
                        },
                        {
                            "page_number": 2,
                            "extracted_text": None,
                            "status": "unreadable",
                            "error_summary": "This page could not be extracted.",
                        },
                    ],
                }
            )

            app.sidebar.radio[0].set_value("Inspect Document")
            app.run()
            app.number_input[0].set_value(1)
            _click_button(app, "Inspect document")

            self.assertIn("Processing: Failed", [message.value for message in app.error])
            self.assertIn(
                "Visible extracted page text",
                [value.value for value in app.text],
            )
            self.assertIn(
                "This page could not be extracted.",
                [message.value for message in app.warning],
            )
            self.assertFalse(app.exception)

            FakeDocumentAPIClient.processing_results[("reader", document_id)]["status"] = (
                "running"
            )
            _click_button(app, "Refresh processing status")
            self.assertIn(
                "Processing: Running",
                [message.value for message in app.info],
            )

            FakeDocumentAPIClient.processing_results[("reader", document_id)]["status"] = (
                "completed"
            )
            _click_button(app, "Refresh processing status")
            self.assertIn(
                "Processing: Completed",
                [message.value for message in app.success],
            )

            FakeDocumentAPIClient.processing_results[("reader", document_id)]["status"] = (
                "not_queued"
            )
            FakeDocumentAPIClient.page_results[("reader", document_id)].update(
                {"total": 0, "pages": []}
            )
            _click_button(app, "Refresh processing status")
            self.assertIn(
                "Processing has not been queued for this document.",
                [message.value for message in app.info],
            )
            self.assertIn(
                "No extracted pages are available yet.",
                [message.value for message in app.info],
            )
            self.assertFalse(app.exception)

    def test_unknown_document_id_displays_error(self) -> None:
        with patch.object(
            api_client_module,
            "DocumentAPIClient",
            FakeDocumentAPIClient,
        ):
            app = AppTest.from_file(self._app_path(), default_timeout=10).run()
            self._login(app)
            FakeDocumentAPIClient.documents["reader"].append(
                {
                    "id": 999,
                    "owner_document_number": 1,
                    "name": "known document",
                }
            )
            app.sidebar.radio[0].set_value("Inspect Document")
            app.run()
            app.number_input[0].set_value(999)
            _click_button(app, "Inspect document")

            self.assertIn("No document found with Document No. 999.", app.error[0].value)
            self.assertFalse(app.exception)

    def test_logout_and_expired_session_clear_local_authentication(self) -> None:
        with patch.object(
            api_client_module,
            "DocumentAPIClient",
            FakeDocumentAPIClient,
        ):
            app = AppTest.from_file(self._app_path(), default_timeout=10).run()
            self._login(app)
            token = app.session_state["access_token"]
            FakeDocumentAPIClient.expired_tokens.add(token)
            app.run()

            self.assertNotIn("access_token", app.session_state)
            self.assertTrue(app.text_input)
            self.assertIn(
                "Your session expired. Please log in again.",
                [message.value for message in app.info],
            )

            self._login(app, "another-reader")
            _click_button(app, "Log out")
            self.assertNotIn("access_token", app.session_state)


if __name__ == "__main__":
    unittest.main()
