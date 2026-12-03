"""Small Psycopg 3 examples using the application's PostgreSQL schema."""

from typing import Any
from uuid import uuid4

from psycopg import IntegrityError

from document_agent.database import psycopg_connection


def check_connection(environment: str | None = None) -> dict[str, Any]:
    """Return server version and the connected role/database."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT version(), current_user, current_database()"
            )
            row = cursor.fetchone()
    return row or {}


def find_document(document_id: int, environment: str | None = None) -> dict[str, Any] | None:
    """Fetch one row using a parameterized query."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, name, file_type, file_size, sha256,
                       imported_at, status, page_count, storage_path
                FROM documents
                WHERE id = %s
                """,
                (document_id,),
            )
            return cursor.fetchone()


def find_document_by_name(
    name: str,
    environment: str | None = None,
) -> dict[str, Any] | None:
    """Fetch a row by untrusted name data without interpolating SQL."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT id, name, file_type FROM documents WHERE name = %s",
                (name,),
            )
            return cursor.fetchone()


def list_document_names(environment: str | None = None) -> list[dict[str, Any]]:
    """Fetch multiple rows and demonstrate cursor cleanup."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT id, name FROM documents ORDER BY id")
            return cursor.fetchall()


def insert_document(
    name: str,
    file_type: str,
    environment: str | None = None,
) -> int:
    """Insert one document, fetch its generated ID, and commit."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO documents (name, file_type, file_size, status)
                VALUES (%s, %s, 0, 'available')
                RETURNING id
                """,
                (name, file_type),
            )
            row = cursor.fetchone()
        connection.commit()
        return int(row["id"])


def update_document_name(
    document_id: int,
    name: str,
    environment: str | None = None,
) -> bool:
    """Update a record using parameters and commit the transaction."""
    with psycopg_connection(environment) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "UPDATE documents SET name = %s WHERE id = %s",
                (name, document_id),
            )
            updated = cursor.rowcount > 0
        connection.commit()
        return updated


def demonstrate_rollback(environment: str | None = None) -> bool:
    """Prove a later constraint error rolls back an earlier write."""
    collection_name = f"stage4-rollback-{uuid4().hex}"
    with psycopg_connection(environment) as connection:
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    "INSERT INTO collections (name) VALUES (%s)",
                    (collection_name,),
                )
                cursor.execute(
                    "INSERT INTO collections (name) VALUES (%s)",
                    (collection_name,),
                )
            connection.commit()
        except IntegrityError:
            connection.rollback()

    with psycopg_connection(environment) as fresh_connection:
        with fresh_connection.cursor() as cursor:
            cursor.execute(
                "SELECT id FROM collections WHERE name = %s",
                (collection_name,),
            )
            return cursor.fetchone() is None
