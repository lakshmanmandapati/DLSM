"""Database environment configuration tests that do not require PostgreSQL."""

import pytest

from document_agent.db.database import (
    DatabaseConfigurationError,
    database_name,
    database_url,
)


def test_development_and_test_databases_are_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "a@local:password")
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DEV_DATABASE", "document_library_dev")
    monkeypatch.setenv("POSTGRES_TEST_DATABASE", "document_library_test")

    development = database_url("development")
    testing = database_url("test")

    assert development.database == "document_library_dev"
    assert testing.database == "document_library_test"
    assert development.host == testing.host == "localhost"
    assert development.port == testing.port == 5432
    assert "a%40local%3Apassword" in development.render_as_string(
        hide_password=False
    )


def test_test_database_name_defaults_to_dedicated_test_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POSTGRES_TEST_DATABASE", raising=False)

    assert database_name("test") == "document_library_test"


def test_database_url_requires_a_local_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    with pytest.raises(DatabaseConfigurationError, match="POSTGRES_PASSWORD"):
        database_url("development")
