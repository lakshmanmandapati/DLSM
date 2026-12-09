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
| `modules_practice/` | Imports, public package exports, and `__main__.py` entry points |

```bash
uv run python -m python_fundamental.models
uv run python -m python_fundamental.oop_examples
uv run python -m python_fundamental.stage3_examples
uv run python python_fundamental/modules_practice/main.py
uv run python -m python_fundamental.modules_practice.document_agent
uv run pytest python_fundamental/tests
```

## Psycopg and SQLAlchemy learning examples

Psycopg 3 examples use context-managed connections/cursors and `%s`
parameters. They demonstrate one-row and multi-row reads, inserts, updates,
commits, a deliberately failed constraint write, rollback, and verification
from a fresh connection:

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands check
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands rollback-demo
```

`python_fundamental.psycopg_examples.find_document()` and
`python_fundamental.sqlalchemy_examples.lookup_document()` perform the same
document lookup using direct SQL and the ORM. SQLAlchemy uses a pooled engine
and short-lived sessions; `session_scope()` rolls back failures and always
closes the session.

Review `python_fundamental/sql_examples.sql` for table relationships, constraints,
CRUD, filtering, ordering, joins, grouping, counts by collection, and a
`ROW_NUMBER()` CTE for each document's latest version. Execute selected query
examples against the migrated database; do not run the whole script as
application setup. Its DDL is instructional and Alembic remains the schema
management mechanism.
