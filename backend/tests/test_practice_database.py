"""Run the database exercises against the current migrated PostgreSQL schema."""

from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from tests.conftest import requires_database


@requires_database
def test_database_learning_examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from python_fundamental import psycopg_examples as sql
    from python_fundamental import sqlalchemy_examples as orm
    from python_fundamental.database import psycopg_connection

    org_id, repository_id = uuid4(), uuid4()
    with psycopg_connection() as conn, conn.cursor() as cursor:
        cursor.execute("INSERT INTO organizations (id, name) VALUES (%s, %s)", (org_id, "Practice test"))
        cursor.execute(
            "INSERT INTO documents_repositories (id, name, org_id) VALUES (%s, %s, %s)",
            (repository_id, "Practice test", org_id),
        )
    try:
        assert sql.check_connection()["current_database"]
        first_name = f"practice-{uuid4().hex}.txt"
        first_id = sql.insert_document(first_name, "TXT", documents_repository_id=repository_id)
        assert sql.find_document(first_id)["name"] == first_name
        assert sql.find_document_by_name(first_name)["id"] == first_id
        assert {"id": first_id, "name": first_name} in sql.list_document_names()
        assert orm.lookup_document(first_id).filename == first_name
        assert orm.update_document_name(first_id, "renamed.txt")
        assert sql.find_document(first_id)["name"] == "renamed.txt"

        second_id = orm.insert_document("second.txt", "TXT", documents_repository_id=repository_id)
        assert sql.update_document_name(second_id, "updated.txt")
        assert orm.lookup_document(second_id).filename == "updated.txt"
        assert orm.pooled_engine() is orm.pooled_engine()
        assert sql.demonstrate_rollback()
        with pytest.raises(IntegrityError):
            orm.demonstrate_orm_rollback()
        with psycopg_connection() as conn, conn.cursor() as cursor:
            cursor.execute("SELECT count(*) AS count FROM organizations WHERE name LIKE 'stage4-orm-rollback-%'")
            assert cursor.fetchone()["count"] == 0
    finally:
        with psycopg_connection() as conn, conn.cursor() as cursor:
            cursor.execute("DELETE FROM organizations WHERE id = %s", (org_id,))
