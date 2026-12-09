"""Setup and migration commands for the PostgreSQL-backed application."""

import argparse
from pathlib import Path

import psycopg
from sqlalchemy import select, text

from document_agent.db.database import (
    DatabaseConfigurationError,
    check_connection,
    session_scope,
)
from document_agent.db.db_models import DocumentModel
from document_agent.documents.file_storage import CATALOGUE_PATH
from document_agent.db.json_migration import migrate_json_catalogue


def _seed_samples() -> int:
    samples = (
        ("Meeting Notes", "TXT"),
        ("Expense Report", "CSV"),
        ("Project Brief", "PDF"),
    )
    with session_scope() as session:
        if session.scalar(select(DocumentModel.id).limit(1)) is not None:
            return 0
        for name, file_type in samples:
            session.add(
                DocumentModel(
                    name=name,
                    file_type=file_type,
                    file_size=0,
                    status="available",
                )
            )
        session.commit()
        session.execute(
            text(
                """
                SELECT setval(
                    pg_get_serial_sequence('documents', 'id'),
                    COALESCE(MAX(id), 1),
                    MAX(id) IS NOT NULL
                )
                FROM documents
                """
            )
        )
        session.commit()
    return len(samples)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="PostgreSQL setup commands")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Show PostgreSQL version, role, and database")
    commands.add_parser("seed-samples", help="Insert the three sample documents")
    commands.add_parser(
        "rollback-demo",
        help="Run the Psycopg transaction rollback exercise",
    )
    migration = commands.add_parser(
        "migrate-json",
        help="Copy the existing JSON catalogue into PostgreSQL",
    )
    migration.add_argument(
        "--path",
        type=Path,
        default=CATALOGUE_PATH,
        help="JSON catalogue backup path (default: data/catalogue.json)",
    )
    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            connection_info = check_connection()
        except (DatabaseConfigurationError, psycopg.Error) as error:
            parser.exit(2, f"Database connection failed: {error}\n")
        for label, value in connection_info.items():
            print(f"{label}: {value}")
    elif args.command == "rollback-demo":
        from python_fundamental.psycopg_examples import demonstrate_rollback

        if demonstrate_rollback():
            print("Rollback verified: the first write was not retained.")
        else:
            print("Rollback verification failed.")
    elif args.command == "seed-samples":
        print(f"Inserted {_seed_samples()} sample records.")
    else:
        result = migrate_json_catalogue(args.path)
        print(
            f"JSON migration verified: {result.imported} imported, "
            f"{result.already_present} already present, {result.total} total. "
            f"Backup retained at {args.path}."
        )


if __name__ == "__main__":
    main()
