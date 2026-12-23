# Python fundamentals

These exercises use the document library to practice Python packaging, object
design, file handling, SQL, and database access. Run the commands from the
repository root.

## Python exercises

| File | Topics |
| --- | --- |
| `models.py` | Dictionaries, classes, dataclasses, method types, mutable defaults, and default factories |
| `oop_examples.py` | Properties, identity and equality, abstract readers, protocols, composition, inheritance, and method resolution |
| `stage3_examples.py` | File handling and a timing decorator that preserves function metadata |
| `document_information.py` | Archived example of analyzing indexed passages with an LLM |
| `modules_practice/` | Imports, public package exports, and `__main__.py` entry points |

```bash
uv run --project backend python -m python_fundamental.models
uv run --project backend python -m python_fundamental.oop_examples
uv run --project backend python -m python_fundamental.stage3_examples
uv run --project backend python python_fundamental/modules_practice/main.py
uv run --project backend python -m python_fundamental.modules_practice.document_agent
uv run --project backend pytest python_fundamental/tests
```

## Psycopg and SQLAlchemy learning examples

Psycopg 3 examples use context-managed connections/cursors and `%s`
parameters. They demonstrate one-row and multi-row reads, inserts, updates,
commits, a deliberately failed constraint write, rollback, and verification
from a fresh connection. Configure a dedicated practice database with the
backend's current PostgreSQL settings and migrate it with Alembic. Run from
the repository root with the backend package on the Python path.

```bash
PYTHONPATH=backend uv run --project backend python -c 'from python_fundamental.psycopg_examples import check_connection; print(check_connection())'
PYTHONPATH=backend uv run --project backend python -c 'from python_fundamental.psycopg_examples import demonstrate_rollback; print(demonstrate_rollback())'
```

`python_fundamental.psycopg_examples.find_document()` and
`python_fundamental.sqlalchemy_examples.lookup_document()` perform the same
document lookup by UUID using direct SQL and the ORM. SQLAlchemy uses a pooled
engine and short-lived sessions. `session_scope()` rolls back failures and always
closes the session. The insert examples accept `documents_repository_id` as a
keyword argument and return a document UUID. They create metadata-only practice
records with a failed status because no original file was uploaded. Use a
dedicated practice database or repository for these writes.

Review `python_fundamental/sql_examples.sql` for an instructional example of
table relationships, constraints, CRUD, filtering, ordering, joins, grouping,
counts by collection, and a `ROW_NUMBER()` CTE for each document's latest
version. This standalone exercise uses its own simplified schema. Run it in an
empty practice database. The current application uses UUID-based repositories
and document records, managed by its Alembic migrations.
