"""Small HTTP client for the Streamlit interface."""

import ipaddress
import mimetypes
import os
from typing import Any
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv


load_dotenv()


class APIClientError(RuntimeError):
    """Raised when the document API cannot complete a request."""


class APIAuthenticationError(APIClientError):
    """Raised when credentials are missing, invalid, expired, or revoked."""


class APIClientConfigurationError(APIClientError):
    """Raised when the document API URL is not safe to use."""


def _validate_base_url(value: str) -> str:
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        parsed.port
    except ValueError as error:
        raise APIClientConfigurationError(
            "DOCUMENT_API_BASE_URL must be a valid HTTP or HTTPS URL."
        ) from error

    if (
        parsed.scheme not in {"http", "https"}
        or hostname is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise APIClientConfigurationError(
            "DOCUMENT_API_BASE_URL must be a valid HTTP or HTTPS URL without "
            "embedded credentials, query, or fragment."
        )

    if parsed.scheme == "http":
        is_loopback = hostname.lower() == "localhost"
        try:
            is_loopback = is_loopback or ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            pass
        if not is_loopback:
            raise APIClientConfigurationError(
                "DOCUMENT_API_BASE_URL must use HTTPS for remote hosts; HTTP is "
                "allowed only for localhost or a loopback address."
            )

    return value.rstrip("/")


class DocumentAPIClient:
    def __init__(
        self,
        access_token: str | None = None,
        *,
        base_url: str | None = None,
    ) -> None:
        self.base_url = _validate_base_url(
            base_url or os.getenv("DOCUMENT_API_BASE_URL", "http://127.0.0.1:8000")
        )
        self.access_token = access_token

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, object] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
        params: dict[str, int] | None = None,
    ) -> Any:
        headers = {}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        try:
            with httpx.Client(timeout=10.0) as client:
                response = client.request(
                    method,
                    f"{self.base_url}{path}",
                    headers=headers,
                    json=json_body,
                    files=files,
                    params=params,
                )
        except httpx.HTTPError as error:
            raise APIClientError(
                "Could not reach the document API. Check that it is running."
            ) from error

        if response.status_code == 401:
            detail = self._response_detail(response)
            raise APIAuthenticationError(detail or "Please log in again.")
        if not response.is_success:
            detail = self._response_detail(response)
            raise APIClientError(detail or "The document API request failed.")
        if response.status_code == 204:
            return None
        try:
            return response.json()
        except ValueError as error:
            raise APIClientError("The document API returned an invalid response.") from error

    @staticmethod
    def _response_detail(response: httpx.Response) -> str | None:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            return None
        return detail if isinstance(detail, str) else None

    def register(self, username: str, password: str) -> dict[str, object]:
        return self._request(
            "POST",
            "/auth/register",
            json_body={"username": username, "password": password},
        )

    def login(self, username: str, password: str) -> dict[str, object]:
        return self._request(
            "POST",
            "/auth/login",
            json_body={"username": username, "password": password},
        )

    def logout(self) -> None:
        self._request("POST", "/auth/logout")

    def current_account(self) -> dict[str, object]:
        return self._request("GET", "/auth/me")

    def list_documents(self) -> list[dict[str, object]]:
        return self._request("GET", "/documents")

    def inspect_document(self, document_id: int) -> dict[str, object]:
        return self._request("GET", f"/documents/{document_id}")

    def processing_status(self, document_id: int) -> dict[str, object]:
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
    ) -> dict[str, object]:
        return self._request(
            "GET",
            f"/documents/{document_id}/pages",
            params={"limit": limit, "offset": offset},
        )

    def upload(self, filename: str, content: bytes) -> dict[str, object]:
        media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, content, media_type)},
        )
