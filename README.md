# Document Library Management System

A document library with page-level PDF extraction, OCR, and question
answering. React and Streamlit use the FastAPI service. The terminal CLI
shares its catalogue and import operations. PostgreSQL stores catalogue
metadata, processing jobs, and extracted text. The original files live in
local managed storage.

## Technology

- Python 3.13
- uv for project and dependency management
- Streamlit for the web interface
- FastAPI and Uvicorn for the REST API
- pypdf for selectable PDF text extraction
- pypdfium2, pytesseract, and Pillow for page rendering and OCR
- Psycopg 3, SQLAlchemy, and Alembic for PostgreSQL access and migrations
- python-dotenv for local environment configuration
- `unittest` for the original tests and pytest for the complete test suite

## Project structure

```text
document-library/
├── document_agent/
│   ├── api/                 FastAPI routes and Streamlit API client
│   ├── auth/                Accounts and sessions
│   ├── db/                  PostgreSQL models, queries, and admin commands
│   ├── documents/           Catalogue, readers, import, and managed storage
│   ├── ocr/                 Tesseract recognition and image preparation
│   ├── processing/          Page extraction, worker, retrieval, and answers
│   ├── cli.py               Terminal interface
│   └── ocr_engine.py         Compatibility imports for the OCR package
├── frontend-react/          React application
├── frontend/                Streamlit application
├── alembic/                 PostgreSQL migrations
├── tests/                   Application and integration tests
├── scripts/                 Benchmark runners
├── benchmarks/              Fixtures and benchmark results
├── docs/                    Development commands and OCR guidance
├── python_fundamental/      Python and SQL exercises and their unit tests
├── incoming/                Local input files, ignored by Git
├── data/                    Local managed document files, ignored by Git
├── main.py                  Root CLI launcher
├── alembic.ini              Migration configuration
├── pyproject.toml           Python project and test configuration
└── uv.lock                  Locked Python dependencies
```

See the [development commands](docs/commands.md) for common tasks and the
[Python fundamentals guide](python_fundamental/README.md) for the exercises.

## Prerequisites

- Python 3.13
- [uv](https://docs.astral.sh/uv/)

## Environment setup

The project was initialized with uv for Python 3.13. For a fresh project, the
equivalent initialization command is:

```bash
uv init --app --name document-library --python 3.13
uv add streamlit
```

In this project, create and synchronize the virtual environment and locked
dependencies with:

```bash
uv sync --locked
```

Scanned-page OCR also requires the Tesseract executable; the Python package
does not install the system program. On macOS, install it with Homebrew:

```bash
brew install tesseract
tesseract --version
```

Ensure `tesseract` is available on `PATH` when running the extractor. On other
operating systems, install Tesseract using the platform's package manager.

The application targets PostgreSQL 18. PostgreSQL is not installed or started
by the Python project. On macOS with Homebrew, install and start it manually:

```bash
brew install postgresql@18
brew services start postgresql@18
```

For other operating systems, install PostgreSQL 18 using its official
installation instructions and ensure it listens on `localhost:5432`.

Connect as a PostgreSQL administrator and create the application role and the
separate development and test databases. Enter the role password at the
interactive prompt; do not put it in SQL history:

```bash
psql -h localhost -p 5432 -U postgres -d postgres
```

```sql
CREATE ROLE document_app LOGIN;
\password document_app
CREATE DATABASE document_library_dev OWNER document_app;
CREATE DATABASE document_library_test OWNER document_app;
```

If the role already exists, use `ALTER ROLE document_app LOGIN;` and
`\password document_app` instead of `CREATE ROLE`.

Copy the placeholders and enter the local role password in the ignored `.env`
file:

```bash
cp .env.example .env
```

`.env.example` contains placeholders only. `.env` is ignored by Git. The
`DOCUMENT_LIBRARY_ENV` setting selects either `development` or `test`; the
database names are separately configurable with `POSTGRES_DEV_DATABASE` and
`POSTGRES_TEST_DATABASE`.

Check the connection and verify the PostgreSQL version, role, and database:

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands check
```

Apply the migrations to the development database and inspect their status:

```bash
DOCUMENT_LIBRARY_ENV=development uv run alembic upgrade head
DOCUMENT_LIBRARY_ENV=development uv run alembic current
uv run alembic history
uv run python -m document_agent.db.db_commands seed-samples
```

Alembic is the normal schema setup path; do not use the DDL examples in
`python_fundamental/sql_examples.sql` to initialize the application database.
Create future revisions with
`uv run alembic revision --autogenerate -m "describe change"`, review the
generated migration, then apply it with `uv run alembic upgrade head`.

## Run the application

Run the interactive CLI menu:

```bash
uv run python main.py
```

Run terminal commands (place source files in `incoming/` first):

```bash
uv run python main.py import meeting-notes.txt report.pdf
uv run python main.py list
uv run python main.py inspect 4
```

Start the Streamlit dashboard:

```bash
uv run streamlit run frontend/app.py
```

Start the FastAPI service:

```bash
DOCUMENT_LIBRARY_ENV=development uv run uvicorn document_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000/docs` for Swagger UI or
`http://127.0.0.1:8000/redoc` for ReDoc. The API uses the same catalogue,
database, readers, importer, and managed storage as the CLI and Streamlit.

With FastAPI running, install the React dependencies and start its dev server:

```bash
npm --prefix frontend-react ci
npm --prefix frontend-react run dev
```

The Vite dev server forwards `/api` requests to FastAPI on port 8000. The
Document Intelligence page starts authenticated research runs and displays
progress, validated results, and exact-version citations. Research runs are
retained in the API process for up to 30 minutes. See the
[research operations and deployment commands](docs/commands.md#run-document-intelligence-research).

Run all tests, including the existing `unittest` tests, against the test
database:

```bash
DOCUMENT_LIBRARY_ENV=test uv run pytest
```

## Current features

- Import TXT, Markdown (`.md`), CSV, and PDFs, including scanned PDFs.
- Automatically assign unique IDs and persist records across application
  restarts.
- List all documents and inspect a document by ID.
- Use the same catalogue operations from the CLI, Streamlit, and API.
- Insert the original three sample records with the `seed-samples` command.
- Store copied documents under `data/documents/` and metadata in PostgreSQL.
- Detect identical content by SHA-256 and preserve separate files with
  different content even when their names match.

Put CLI source files in `incoming/`; imports are copied, and the originals are
left unchanged. Streamlit uploads use the same import service and temporary
staging is cleaned up automatically. The `data/` and `incoming/` directories
are local and ignored by Git.

PostgreSQL stores a globally unique internal document ID, an owner-specific
document number, original name, file type, byte size, SHA-256, timezone-aware
import timestamp, status, page count, description, collection relationship,
and managed-file path. The copied file contents remain in `data/documents/`;
they are not stored in PostgreSQL.

The existing PDF reader keeps selectable text from nonblank pages and reports
when no selectable text is available. Imports accept valid scanned PDFs without
running OCR; authenticated API uploads queue them for background extraction.
The upload accepts PDFs and supported text formats. Image files can be
processed as scans embedded in a PDF.

## Stage 8 Part 2 page extraction

`extract_document_pages()` in `document_agent/processing/page_extractor.py`
returns one result per PDF page, numbered from 1. Digital pages use native
text. Scanned, mixed, and ambiguous pages use PDFium rendering and Tesseract
OCR. The classifier skips confidently blank pages and flags unreadable pages.
TXT, Markdown, and CSV inputs use the existing readers and return one logical
page. OCR, rendering, and unreadable-page failures are reported in the affected
page result without stopping extraction of other pages. Tesseract must be
installed separately as described above. The extractor itself returns results
without writing to PostgreSQL; the worker below persists them for claimed jobs.

## Stage 8 Part 3 background worker

The separate PostgreSQL worker claims pending processing jobs using row locks
and `SKIP LOCKED`, renews active leases, and recovers expired claims. It stores
page results and completes a job in one transaction. Retry eligibility and
bounded exponential retry delays are stored in PostgreSQL so every worker sees
the same schedule. Configure one shared
`DOCUMENT_PROCESSING_MAX_ATTEMPTS` value (default `3`) for all worker processes.
Lease durations must be at least three seconds; heartbeats run every third of
the lease duration. Each successful authenticated API upload creates its
document, initial version, and pending processing job in one database
transaction. The upload request does not run OCR. Owner-scoped status and page
results are available through the API and Streamlit as described below.

Run the worker continuously, process at most one available job, or stop after
a configured number of jobs:

```bash
DOCUMENT_PROCESSING_MAX_ATTEMPTS=3 DOCUMENT_LIBRARY_ENV=development \
  uv run python -m document_agent.processing.worker
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --once
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker \
  --poll-interval 5 --max-jobs 25 --lease-seconds 300
uv run python -m document_agent.processing.worker --help
```

The worker uses PostgreSQL directly and does not require a separate queue
service.

The intelligent OCR integration is experimental and disabled by default. Set
`INTELLIGENT_OCR_ENABLED=true` in the local `.env` file to select it for PDF
pages that need OCR; set it to `false` to use the legacy Tesseract fallback.
Restart the worker after changing this setting because an already-running
process does not reload its environment.

## Stage 8 Part 5 processing visibility

Authenticated document owners can retrieve the latest version's processing
status with `GET /documents/{document_id}/processing-status` and its extracted
pages with `GET /documents/{document_id}/pages?limit=50&offset=0`. Page results
are limited to 100 per request. Documents without a processing job report
`not_queued`; documents not owned by the authenticated account return 404.
Error summaries are sanitized, while authorized owners can read their own
extracted page text. The Streamlit inspection view shows processing state and
paginated page results, with a manual refresh button.

## What Stage 3 adds

Stage 1 provided sample records and in-memory interfaces. Stage 2 added Python
OOP learning examples. Stage 3 added actual format-specific reading, safe
copies into application storage, content deduplication, and JSON persistence.
Stage 4 replaces normal JSON persistence with PostgreSQL while keeping the
Stage 3 readers, file copies, and importer. Stage 5 adds a FastAPI interface
over those same catalogue and importer operations. Stage 6 adds bounded text
previews to terminal and API document inspection, verifies JSON migration
conflicts and managed-file references, and strengthens failed-import cleanup.

CSV rows are yielded from inside a `with` block: the file remains open while
the generator is being consumed and closes when iteration finishes or the
generator is explicitly closed. If iteration stops early, close the generator;
merely dropping a still-referenced generator does not close it immediately.
Streamlit stages uploads inside a `TemporaryDirectory`; its context manager
removes staged files even if reading fails. The sample timing decorator uses
`functools.wraps` and a `finally` block.

Import and storage paths reject traversal and symbolic links in checked input
paths, and stored files are created without overwriting existing files. A
narrow time-of-check/time-of-use race remains: another process changing paths
between validation and opening/copying could alter the target. This learning
project does not use descriptor-relative file operations to defend against a
hostile concurrent filesystem actor.

## Stage 6 inspection previews and migration checks

The CLI `inspect` command and API `GET /documents/{document_id}` return a
bounded preview (up to 1,000 characters) using the existing format readers.
The API detail response adds `preview`, `preview_message`, and
`preview_truncated`; it continues to omit managed-storage paths. Missing,
empty, unsupported, unreadable, or non-text content produces an explanatory
message instead of a filesystem path or an unhandled reader exception. A PDF
with no selectable text indicates that OCR may be required.

If catalogue persistence fails after a file is copied, the importer checks
whether a document or version still references that managed filename before
removing it. If that reference check cannot reach the catalogue, it preserves
the copy rather than risk breaking an existing reference. Because filesystem
copies and PostgreSQL transactions cannot be committed atomically, such an
unavailable-catalogue failure can leave an unreferenced file for manual
cleanup; the importer logs this case.

The JSON migration tests verify preserved IDs and metadata, the managed-file
reference, the initial version, backup-file preservation, and safe repeat runs.
They also reject missing managed files and conflicting existing IDs. The
Stage 3 JSON format stores only the current document metadata, not historical
version lists, so migration can create an initial version but cannot recreate
versions that were never recorded. The repository does not include a
`data/catalogue.json` backup; run the documented migration command only when
you have the actual backup and managed files, and verify against the designated
database before changing or removing that backup.

Run API and PostgreSQL integration tests only against the test database:

```bash
DOCUMENT_LIBRARY_ENV=test uv run pytest tests/test_api.py tests/test_postgres.py
```

The fixtures verify the selected database is `document_library_test` before
applying migrations or writing test records. No development-database migration
or data change is part of Stage 6.

## Stage 4 database schema

Alembic creates one relational schema shared by Psycopg and SQLAlchemy:

- `collections` has a unique, non-empty name.
- `documents` stores Stage 3 metadata. `collection_id` optionally references
  `collections`; a collection may contain many documents.
- `versions` stores version metadata and references one document. Deleting a
  document cascades to its versions; deleting a collection clears the
  document's optional collection reference.

Primary keys are generated identity integers. File type, status, non-negative
sizes/page counts, SHA-256 length, unique content hashes/managed paths, and
valid version numbers are constrained in PostgreSQL. Migration `0001_initial`
creates the three related tables; `0002_description` adds the optional
document description without replacing existing rows.

The JSON migration command preserves document IDs and managed-file paths,
verifies imported rows, and leaves `data/catalogue.json` untouched as a backup:

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands migrate-json
```

Run it again safely to verify idempotence. Confirm the printed verification
before archiving or removing the backup manually. Existing managed files are
validated and remain in `data/documents/`.

## Tests and database separation

The regular suite retains the Stage 1–3 tests. PostgreSQL integration tests
are explicitly pinned to `document_library_test`, verify that the connected
database is exactly that name, and require PostgreSQL 18 before applying
migrations or writing. They never run destructive setup against the
development database.

```bash
DOCUMENT_LIBRARY_ENV=test uv run alembic upgrade head
DOCUMENT_LIBRARY_ENV=test uv run pytest
```

If PostgreSQL 18, credentials, or the test database is unavailable, the
integration tests report a clear skip reason; they are not counted as passed.
Install and configure the local server and role before treating database
integration as verified.

## Stage 5 API

The API is defined in `document_agent/api.py` and exposes:

- `GET /documents` to list documents, optionally filtered by `file_type`
  (`TXT`, `PDF`, `CSV`, or `MD`) and a `limit` from 1 to 100.
- `GET /documents/{document_id}` to inspect metadata, version history, and a
  bounded content preview.
- `POST /documents/search` with `{"question": "..."}` to search extracted page
  text for keywords in the authenticated user's latest document versions.
- `POST /documents/ask` with `{"question": "..."}` to generate a grounded answer
  from retrieved page passages using Groq.
- `POST /documents/upload` to upload one file as multipart form field `file`.

Document search ignores common question words, ranks matching passages by the
number of distinct search terms found, and returns at most 10 passages of up to
500 characters. Only pages with `extracted` or `ocr_extracted` status are
searched. An empty `results` list is accompanied by
`"insufficient_evidence": true`. This is keyword retrieval, not generated or
semantic question answering.

Grounded answers use the Groq SDK. Set `GROQ_API_KEY`, `GROQ_MODEL`, and the
[shared Groq allowance](docs/commands.md#configure-the-shared-groq-allowance)
in the local `.env` file. The default model is `openai/gpt-oss-20b`. If retrieval
returns no passages, the API reports insufficient evidence without contacting
Groq. Sources in responses are copied from retrieval results, not generated by
the model. Provider timeouts, rate limits, and failures return sanitized
responses.

Authenticated document responses include a per-owner `owner_document_number`
displayed in the interface as “Document No.” The `id` field remains the
globally unique internal ID used by API path parameters.

The API provides one SQLAlchemy session per request and passes it through the
shared catalogue and importer. Uploads are staged in a temporary directory and
processed through the existing safe import workflow. Duplicate content returns
HTTP 409, unsupported formats return HTTP 415, unreadable uploads return a
client error, and valid PDFs without selectable text are accepted for background
OCR. Their upload response remains unchanged; the bounded preview explains
that OCR may be needed.
Pydantic response models include document and version metadata without
internal managed-storage paths; the detail response includes preview status
without exposing those paths. Raw database errors are not returned.

Example requests (with the API running, the development database migrated,
and an access token returned by `/auth/login`):

```bash
curl -H 'Authorization: Bearer <access-token>' \
  'http://127.0.0.1:8000/documents?file_type=PDF&limit=10'
curl -H 'Authorization: Bearer <access-token>' \
  'http://127.0.0.1:8000/documents/1'
curl -H 'Authorization: Bearer <access-token>' \
  -H 'Content-Type: application/json' \
  --data '{"question":"What was the annual revenue?"}' \
  http://127.0.0.1:8000/documents/search
curl -H 'Authorization: Bearer <access-token>' \
  -H 'Content-Type: application/json' \
  --data '{"question":"What was the annual revenue?"}' \
  http://127.0.0.1:8000/documents/ask
curl -H 'Authorization: Bearer <access-token>' \
  -F 'file=@incoming/meeting-notes.txt' \
  http://127.0.0.1:8000/documents/upload
```

API integration tests use only `document_library_test`, require PostgreSQL 18,
and upgrade that database through Alembic. Run them with the complete suite:

```bash
DOCUMENT_LIBRARY_ENV=test uv run pytest
```

## Stage 7 authentication and document ownership

The API now supports account registration, login, session inspection, and
logout. Passwords are stored as Argon2id hashes. Login returns an opaque bearer
token; PostgreSQL stores only its SHA-256 hash, and sessions expire after
`DOCUMENT_SESSION_TTL_MINUTES` (60 minutes by default, configurable from 1 to
1440). `.env.example` documents this setting and the Streamlit API base URL.

Document listing, detail, preview, and upload endpoints require a valid bearer
token. Every API catalogue operation and duplicate-content check is scoped to
the authenticated owner, so one account cannot list, inspect, preview, or
deduplicate against another account's documents. Legacy documents retain their
IDs and file references with a NULL owner and are deliberately inaccessible
through authenticated API routes. The CLI remains a trusted local operator
interface and is not an account-facing client.

The Streamlit interface registers or logs in through the API, retains the
token in its session state, and uses the same authenticated API client for
upload, listing, inspection, and logout. It no longer accesses PostgreSQL or
the importer directly. The client requires HTTPS for remote API URLs. HTTP is
allowed only for `localhost` or a loopback IP address during local development;
it rejects remote HTTP URLs before sending requests. Bearer tokens are sent
only in the Authorization header and are not written to logs.

Concurrent uploads of identical content by the same account serialize on a
PostgreSQL transaction-level advisory lock keyed by owner and SHA-256. The
existing `(owner_id, sha256)` unique constraint remains the database-level
guard, while owner-prefixed managed filenames keep different accounts'
identical uploads separate.

Migration `0003_users_and_ownership` refuses to downgrade while users,
sessions, owned documents, or duplicate global content hashes exist. A
downgrade would otherwise discard authentication/ownership data or restore a
global hash constraint incompatible with valid per-owner duplicates. The
refusal happens before schema changes, so the migration remains at Stage 7 and
the database contents are preserved. Export or explicitly migrate the data
before considering a downgrade; the migration does not delete managed files.

Example API authentication and an authenticated document request:

```bash
curl -X POST http://127.0.0.1:8000/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"username":"reader1","password":"<at-least-12-characters>"}'
curl -X POST http://127.0.0.1:8000/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"reader1","password":"<at-least-12-characters>"}'
curl -H 'Authorization: Bearer <access-token>' \
  http://127.0.0.1:8000/documents
```

Keep the returned access token private. The API intentionally returns HTTP 401
for document requests without a valid session. Stage 7 adds account
authentication and owner isolation; no later-stage features are included.
