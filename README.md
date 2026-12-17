# Document Agent

Document Agent is a self-hostable document library and question-answering workspace. Upload files into repositories, let the backend extract and index their contents, then search or chat over that material with citations back to the source pages.


## What it does

- **Manage a document library.** Create and rename repositories, upload files, review indexing status, inspect extracted passages, preview or download originals, rename or delete files, and reindex with different chunk settings.
- **Read common office and text formats.** The upload pipeline accepts PDF, DOCX, XLSX,ML, TXT, Markdown, CSV, ZIP. ZIP extraction is bounded by configurable entry, size, compression-ratio, and nesting limits.
- **Search and explore evidence.** Search uses vector similarity and optional PostgreSQL full-text search, with optional reranking. The embedding map projects indexed passages into a navigable 3D view.
- **Ask questions with source citations.** RAG mode retrieves evidence and answers from it. Agent mode can perform several repository-scoped searches and read document sections. Conversations are saved, support streaming, and include confidence notes, feedback, and Markdown export.
- **Share read-only views.** Authenticated users can create expiring or revocable public links to an answer, conversation, or repository summary. Public views do not expose original file downloads.
- **Operate the service.** The API includes health and readiness checks, request IDs, security headers, rate limits, audit events, and configurable storage and AI providers.

The React client talks to the FastAPI application in this repository. The installation has one username/password account; that account owns an organization, and repositories and documents are isolated within that organization. This is a personal workspace model rather than a multi-user team product.

## Request and ingestion flow

```text
Browser → FastAPI → validate and store upload → queue ingestion
                                      ↓
         extract text / OCR → page-aware chunks → embeddings in PostgreSQL + pgvector
                                      ↓
Browser question → retrieve evidence → RAG answer or Agent tools → citations and saved chat
```

Uploads are size- and format-checked before they are stored. Ingestion can run through Celery and Redis or inline in the API process. The extraction pipeline handles text-bearing documents and can OCR scanned PDFs and images through the configured OCR provider. Chunk embeddings are stored with their model name, and retrieval only uses embeddings produced by the currently configured model.

For RAG chats, the service can rewrite follow-up questions using recent conversation history, retrieve chunks within the selected repository and optional document scope, and ask the configured LLM to answer from those chunks. Agent mode uses repository-scoped search, document-listing, and passage-reading tools. Both modes save messages and citations in the database. Streaming uses Server-Sent Events.

## Project map

```text
backend/
  app/main.py                  FastAPI setup, middleware, lifespan, and route registration
  app/api/v1/                  Authentication, users, repositories, documents, search, chat, sharing
  app/core/                    Settings, auth/security, rate limiting, health, logging, middleware
  app/db/                      Async database setup and Alembic migrations
  app/models.py, schemas.py    SQLAlchemy data model and Pydantic API contracts
  app/services/                Extraction, OCR, chunking, embeddings, retrieval, LLM, storage, exports
  app/tasks/ingestion.py       Durable document processing and recovery
  app/eval/                    Retrieval and answer evaluation harness
  tests/                       API, database, security, ingestion, and service tests
frontend-react/
  src/App.tsx                   Browser routes and protected workspace shell
  src/pages/                    Login, repository, upload, search, chat, share, status, document views
  src/api/                      Typed API clients and streaming response handling
  src/components/               Shared workspace, document, answer, and sharing UI
  tests/                        Browser integration journey
```

## Run locally

### Requirements

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Node.js and npm
- PostgreSQL with the `pgvector` extension
- Redis when using Celery ingestion
- Tesseract when using the default Tesseract OCR provider

### Configure and start the backend

Create a local settings file and edit the database and provider values as needed:

```bash
cd backend
cp .env.example .env
```

Apply the schema and start the API:

```bash
uv sync --locked
uv run --locked alembic upgrade head
uv run --locked uvicorn app.main:app --reload --reload-include '.env' --port 8000 --no-access-log
```

For background processing, start a worker in another terminal from `backend/`:

```bash
uv run --locked celery -A app.core.celery_app worker --pool=solo -Q celery
```

For a small local setup without Redis or a worker, set `INGESTION_MODE=inline` in `backend/.env`. Inline mode processes queued documents in the API process.

New uploads default to `DEFAULT_CHUNK_STRATEGY=layout_recursive`, with a 500-token limit and up to 50 tokens of overlap within sections. The splitter uses document headings, paragraphs, lists and detected tables where available, retaining page references and section metadata. Files that contain only extracted text use recursive text splitting. Existing documents retain their stored chunks until reindexed. The upload and reindex forms also support the earlier strategies.

### Enable repository topic analysis

Topic analysis is off by default. Set `INFORMATION_PROFILING_ENABLED=true` and configure the Groq model to allow indexed passages to be sent to it for analysis. Documents become searchable as soon as their embeddings are ready. A separate job builds the topic inventory. With Celery, run a second worker for that queue:

```bash
uv run --locked celery -A app.core.celery_app worker -n profiling@%h -Q profiling --concurrency=1
uv run --locked celery -A app.core.celery_app beat
```

Run the worker and beat commands in separate terminals. Beat schedules recovery for interrupted jobs. Inline mode starts a separate topic worker and runs recovery automatically. Use **Analyze topics** or **Retry topic analysis** on a ready document to build or resume its inventory using the existing passages.

On the first run, open the frontend and choose **Create account**. Signup is available only while the installation has no account; subsequent visits use **Log in**.

### Start the frontend

In another terminal:

```bash
cd frontend-react
npm ci
npm run dev
```

Vite serves the UI and proxies `/api` requests to `http://127.0.0.1:8000`, preserving the `/api/v1` path. Set `DOCUMENT_API_PROXY_TARGET` if the backend uses a different address. For a separately hosted frontend, set `VITE_API_BASE_URL` at build time to the full versioned API URL and configure `FRONTEND_ORIGIN` on the backend.

## Providers and storage

Provider settings are defined in [backend/app/core/config.py](backend/app/core/config.py) and documented in [backend/.env.example](backend/.env.example). The default LLM provider is Groq; set `GROQ_API_KEY` and an allowed `GROQ_MODEL`. Embeddings can use local, OpenAI, Gemini, or mock providers. OCR supports Tesseract, EasyOCR, PaddleOCR, or mock. Vision processing is optional. Storage can use the local filesystem or S3-compatible object storage.

Mock LLM, embedding, and OCR providers are useful for development and deterministic browser checks. If using hosted or mock embeddings and you want to skip optional local embedding model dependencies, install with `uv sync --locked --no-group local-embeddings`. Changing `.env` values on a running server may require a restart; the documented local Uvicorn command watches that file.

## Tests and checks

```bash
(cd backend && uv run --locked python -m pytest)
(cd frontend-react && npm run build)
(cd frontend-react && npm run lint)
```

Backend database tests use PostgreSQL. Set `SKIP_DB_TESTS=1` for a faster run without database-dependent coverage. The browser integration test requires a running frontend and a backend connected to a dedicated test database:

```bash
(cd frontend-react && npm run test:e2e -- http://127.0.0.1:5173)
```

Use mock LLM, embedding, and OCR providers, local storage, and inline ingestion for that browser run. The test creates an account on an empty instance and uploads its own fixtures; do not point it at a workspace containing data you need to keep. Set `CHROME_BIN` if Chromium is installed outside the runner's default locations.

## Deployment notes

Install backend production dependencies from `backend/` with `uv sync --locked --no-dev` (add `--no-group local-embeddings` when using hosted embeddings). Run Alembic migrations before starting the API. Set `ENV=production`, a generated `SECRET_KEY` of at least 32 random characters, database and provider credentials, and the correct frontend origin. Configure durable storage for the deployment; local storage is tied to the lifetime and filesystem of the host.

Build the frontend with `npm run build` and serve `frontend-react/dist`. The web host must route SPA paths such as `/ask`, `/documents/:id`, and `/share/:token` to `index.html`. Keep API proxy paths intact and disable response buffering for chat event streams. In Celery mode, deploy Redis and at least one worker alongside the API.


