"""Connection and session helpers for the database learning exercises."""

import os
from contextlib import contextmanager
from functools import lru_cache

import psycopg
from psycopg.rows import dict_row
from sqlalchemy import URL, create_engine, make_url
from sqlalchemy.orm import Session

from app.core.config import Settings


def database_url(environment: str | None = None) -> URL:
    config = Settings()
    selected = environment or os.getenv("DOCUMENT_LIBRARY_ENV")
    if selected == "test":
        selected = "testing"
    if selected not in (None, "development", "testing"):
        raise ValueError("Select the development or testing database for these exercises.")

    legacy_database = None
    if selected == "development":
        legacy_database = os.getenv("POSTGRES_DEV_DATABASE")
    elif selected == "testing":
        legacy_database = os.getenv("POSTGRES_TEST_DATABASE")
    if selected and not legacy_database and config.ENV != selected:
        raise ValueError(f"Set ENV={selected} and configure its database before running the exercises.")

    if config.DATABASE_URL:
        url = make_url(config.SQLALCHEMY_SYNC_DATABASE_URI).set(drivername="postgresql+psycopg")
        return url.set(database=legacy_database) if legacy_database else url
    return URL.create(
        "postgresql+psycopg", username=config.POSTGRES_USER, password=config.POSTGRES_PASSWORD,
        host=config.POSTGRES_HOST, port=config.POSTGRES_PORT, database=legacy_database or config.POSTGRES_DB,
    )


def psycopg_connection(environment: str | None = None):
    url = database_url(environment).set(drivername="postgresql")
    return psycopg.connect(url.render_as_string(hide_password=False), row_factory=dict_row, client_encoding="UTF8")


def check_connection(environment: str | None = None) -> dict:
    with psycopg_connection(environment) as connection, connection.cursor() as cursor:
        cursor.execute("SELECT version(), current_user, current_database()")
        return cursor.fetchone() or {}


@lru_cache(maxsize=4)
def _engine(url: URL):
    return create_engine(url, pool_pre_ping=True, connect_args={"client_encoding": "UTF8"})


def get_engine(environment: str | None = None):
    return _engine(database_url(environment))


@contextmanager
def session_scope(environment: str | None = None):
    with Session(get_engine(environment), expire_on_commit=False) as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise
