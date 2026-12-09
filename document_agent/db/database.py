"""Database configuration, SQLAlchemy engine pooling, and session helpers."""

import os
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Generator

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from sqlalchemy import URL, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session


load_dotenv()


class DatabaseConfigurationError(RuntimeError):
    """Raised when database environment variables are missing or invalid."""


def _environment_name(environment: str | None = None) -> str:
    value = environment or os.getenv("DOCUMENT_LIBRARY_ENV", "development")
    if value not in {"development", "test"}:
        raise DatabaseConfigurationError(
            "DOCUMENT_LIBRARY_ENV must be 'development' or 'test'."
        )
    return value


def database_name(environment: str | None = None) -> str:
    """Return the configured database name for development or tests."""
    selected = _environment_name(environment)
    variable = (
        "POSTGRES_DEV_DATABASE"
        if selected == "development"
        else "POSTGRES_TEST_DATABASE"
    )
    default = (
        "document_library_dev"
        if selected == "development"
        else "document_library_test"
    )
    return os.getenv(variable, default)


def database_url(environment: str | None = None) -> URL:
    """Build a safely escaped PostgreSQL URL from local environment variables."""
    password = os.getenv("POSTGRES_PASSWORD")
    if not password:
        raise DatabaseConfigurationError(
            "Set POSTGRES_PASSWORD in the local .env file before connecting."
        )
    try:
        port = int(os.getenv("POSTGRES_PORT", "5432"))
    except ValueError as error:
        raise DatabaseConfigurationError("POSTGRES_PORT must be a number.") from error
    return URL.create(
        "postgresql+psycopg",
        username=os.getenv("POSTGRES_USER", "document_app"),
        password=password,
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=port,
        database=database_name(environment),
    )


def psycopg_connection(environment: str | None = None) -> psycopg.Connection:
    """Open a Psycopg 3 connection using the selected local database."""
    url = database_url(environment).set(drivername="postgresql")
    return psycopg.connect(
        url.render_as_string(hide_password=False),
        row_factory=dict_row,
    )


def check_connection(environment: str | None = None) -> dict[str, Any]:
    """Return server version and the connected role/database."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT version(), current_user, current_database()"
            )
            row = cursor.fetchone()
    return row or {}


@lru_cache(maxsize=2)
def _engine_for(environment: str) -> Engine:
    return create_engine(database_url(environment), pool_pre_ping=True)


def get_engine(environment: str | None = None) -> Engine:
    """Return a pooled engine for the explicitly selected environment."""
    return _engine_for(_environment_name(environment))


@contextmanager
def session_scope(environment: str | None = None) -> Generator[Session, None, None]:
    """Provide a session that rolls back failures and always closes."""
    session = Session(get_engine(environment))
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_context(
    session: Session | None = None,
    environment: str | None = None,
) -> Generator[Session, None, None]:
    """Reuse a supplied session or create a short-lived catalogue session."""
    if session is not None:
        yield session
        return
    with session_scope(environment) as owned_session:
        yield owned_session
