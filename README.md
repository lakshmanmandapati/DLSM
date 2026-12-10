# Document Library

A PostgreSQL-backed document library with a React web app, FastAPI service, and
local command-line and Streamlit interfaces. Users can upload and organize
documents, extract text page by page, inspect processing results, and ask
questions grounded in their files. Document Intelligence can research across
an account's library and return answers with citations to exact document
versions and pages.

## What it does

- Supports PDF, TXT, Markdown, and CSV imports. Files are copied into managed
  local storage; catalogue records, versions, ownership, and processing state
  are stored in PostgreSQL.
- Provides account registration and login, bearer-token sessions, and
  owner-scoped document access.
- Extracts selectable PDF text directly and uses PDF rendering and Tesseract
  OCR for scanned or ambiguous pages. Extraction runs in a separate worker,
  with persisted status, page results, leases, and retries.
- Builds structured document profiles in a separate intelligence worker and
  supports research across documents, collections, versions, and extracted
  pages. Research results are validated and cite their source pages.
- Offers keyword search and Gemini-powered grounded answers, with source passages
  returned alongside answers.
- Detects duplicate content per account and keeps historical document
  versions.

## Project layout

```text
.
├── document_agent/
│   ├── api/                 FastAPI app, API clients, research routes/contracts
│   ├── auth/                Account and session services
│   ├── db/                  SQLAlchemy models, PostgreSQL repositories, commands
│   ├── documents/           Import, readers, catalogue, previews, file storage
│   ├── ocr/                 OCR configuration, preprocessing, recognition
│   └── processing/          Extraction, workers, retrieval, profiles, research
├── frontend-react/          React and TypeScript web application
├── frontend/                Streamlit interface
├── alembic/versions/        PostgreSQL schema migrations
├── tests/                   Application and integration tests
├── scripts/                 OCR and PDF-classification benchmark runners
├── benchmarks/              Benchmark fixtures and results
├── docs/                    Operational commands and OCR notes
├── python_fundamental/      Python and database learning examples
├── incoming/                Local files imported by the CLI (Git-ignored)
├── data/documents/          Managed copies of imported files (Git-ignored)
├── main.py                  CLI launcher
├── pyproject.toml           Python dependencies and project configuration
└── frontend-react/package.json  Frontend dependencies and scripts
```

The React app contains the dashboard, library, upload, document detail, and
Document Intelligence pages. FastAPI is the shared backend for the React and
Streamlit clients. The CLI is a trusted local operator interface that imports,
lists, and inspects documents.

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Node.js and npm for the React app
- PostgreSQL (the project is configured and documented for PostgreSQL 18)
- Tesseract OCR for scanned-page extraction
- A Gemini API key for generated answers and document intelligence

## Setup

Install dependencies and create a local environment file:

```bash
uv sync --locked
npm --prefix frontend-react ci
cp .env.example .env
```

Edit `.env` with your PostgreSQL connection values. Keep the separate
development and test databases configured as `POSTGRES_DEV_DATABASE` and
`POSTGRES_TEST_DATABASE`. Set `GEMINI_API_KEY` and, if needed, `GEMINI_MODEL` for
model-backed features. `.env.example` contains placeholders; keep real
credentials in the ignored `.env` file.

Install and start PostgreSQL using your platform's package manager. Create the
application role and the configured development and test databases. For a
local PostgreSQL server, connect as an administrator and run:

```sql
CREATE ROLE document_app LOGIN;
\password document_app
CREATE DATABASE document_library_dev OWNER document_app;
CREATE DATABASE document_library_test OWNER document_app;
```

Set the role password in `.env` and configure the database names if you used
different names. Then check the connection and apply the current schema:

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands check
DOCUMENT_LIBRARY_ENV=development uv run alembic upgrade head
```

Install Tesseract separately. On macOS with Homebrew:

```bash
brew install tesseract
tesseract --version
```

For detailed PostgreSQL setup, Gemini quota coordination, worker operation,
research limits, and OCR guidance, see [Development commands](docs/commands.md)
and [OCR notes](docs/ocr.md).

## Run locally

Run each service in a separate terminal from the repository root. Start the
API, both background workers, and the React development server:

```bash
DOCUMENT_LIBRARY_ENV=development uv run uvicorn document_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode intelligence
npm --prefix frontend-react run dev
```

Open the Vite URL printed in the terminal. The frontend proxies API requests
to FastAPI on port 8000. The API documentation is available at
`http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/redoc`.

The extraction worker processes uploaded document pages. The intelligence
worker builds or refreshes structured profiles for extracted versions. Use
`--once`, `--max-jobs`, and `--help` to control worker runs. Research runs in
the API process and does not require a separate research worker.

Run the CLI or Streamlit interface when needed:

```bash
uv run python main.py
PYTHONPATH="$PWD" uv run streamlit run frontend/app.py
```

The CLI imports files placed in `incoming/`:

```bash
uv run python main.py import meeting-notes.txt report.pdf
uv run python main.py list
uv run python main.py inspect 4
```

## Configuration

The main settings are documented in `.env.example`:

| Setting | Purpose |
| --- | --- |
| `DOCUMENT_LIBRARY_ENV` | Selects the development or test database configuration. |
| `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | PostgreSQL connection settings. |
| `POSTGRES_DEV_DATABASE`, `POSTGRES_TEST_DATABASE` | Separate application and test databases. |
| `DOCUMENT_API_BASE_URL` | API URL for the Streamlit client. |
| `DOCUMENT_SESSION_TTL_MINUTES` | Account session lifetime. |
| `DOCUMENT_PROCESSING_MAX_ATTEMPTS` | Extraction worker retry limit shared by worker processes. |
| `DOCUMENT_INTELLIGENCE_MAX_ATTEMPTS` | Intelligence worker retry limit shared by worker processes. |
| `INTELLIGENT_OCR_ENABLED` | Enables the optional intelligent OCR integration; disabled by default. |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Provider credentials and model for generated answers and intelligence. |
| `GEMINI_SHARED_*`, `GEMINI_QUOTA_SCOPE` | Shared PostgreSQL-coordinated Gemini request and token allowances. Set an actual positive `ITPM`, `TPM`, or `TPD` allowance before model requests. |

Only configured quota dimensions are enforced. Set request and output limits to
the account's actual allowances when available; zero means that dimension is
unknown to the local admission check. Oversized requests are rejected before
provider dispatch, while temporary capacity shortages can be retried on the
same research run. Query understanding allows 1,536 completion tokens, research
extraction 2,048, document profiling 4,096, answer generation 1,024, and answer
association review 1,536.
Research request payloads are bounded to 8,192 serialized bytes per call, then
source windows are shortened at safe UTF-8 boundaries when needed. Estimated
tokens are checked separately against configured provider allowances, with a
25% reserve margin plus 32 framing tokens. A request that cannot fit an empty
configured quota window returns a permanent provider-budget error. Temporary
exhaustion schedules a bounded retry in the current API
process while preserving the research cursor and validated work. Completed
research batches checkpoint their typed execution cursor, request, activity, and
validated result state in PostgreSQL. A restart resumes from the latest completed
checkpoint; work in the batch interrupted by the restart is retried from that
checkpoint. Cancellation and the 30-minute run deadline bound that wait.

For GPT-OSS token estimates, install dependencies and prepare the tokenizer
vocabulary during setup, while network access is available:

```bash
uv sync --locked
TIKTOKEN_CACHE_DIR="$HOME/.cache/data-gym" uv run python -c 'import tiktoken; print(tiktoken.get_encoding("o200k_harmony").name)'
```

This prints `o200k_harmony` and caches its `o200k_base.tiktoken` vocabulary in
`~/.cache/data-gym/`. Set `TIKTOKEN_CACHE_DIR=~/.cache/data-gym` in the
application environment so requests find the same prepared resource. Requests
only open that resource; they do not download it. If it is unavailable, admission
falls back to the offline heuristic. Local Harmony estimates include the schema,
a 25% reserve margin and 32 framing tokens, but do not reproduce Gemini's
server-side serialization exactly.

For remote API URLs, use HTTPS. HTTP is accepted only for localhost or a
loopback IP during local development.

## API overview

All document routes require a valid bearer token. The principal routes are:

| Route | Purpose |
| --- | --- |
| `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Account and session operations. |
| `GET /documents`, `GET /documents/{id}` | List and inspect owned documents, versions, and preview. |
| `POST /documents/upload` | Upload a file and queue extraction. |
| `GET /documents/{id}/processing-status`, `GET /documents/{id}/pages` | Read extraction status and paginated page results. |
| `POST /documents/search`, `POST /documents/ask` | Search extracted passages or generate a grounded answer. |
| `POST /documents/research` and `/documents/research/{run_id}/*` | Start and manage a Document Intelligence research run. |
| `GET /documents/{id}/versions/{version_id}/pages/{page_number}` | Read a cited page from an exact document version. |

See `/docs` for request and response schemas. Research behavior and limits are
described in the [operations guide](docs/commands.md#run-document-intelligence-research).

## Development

Run the test suite against the separately configured test database:

```bash
DOCUMENT_LIBRARY_ENV=test uv run alembic upgrade head
DOCUMENT_LIBRARY_ENV=test uv run pytest
```

The test fixtures verify the selected database name before database-backed
tests write data. Follow the repository's database approval requirements
before automated PostgreSQL access or migrations.

Frontend checks:

```bash
npm --prefix frontend-react run lint
npm --prefix frontend-react run build
```

Python benchmark runners are in `scripts/`; benchmark inputs and reports are
under `benchmarks/` and `data/`.
