# React and FastAPI integration report

## Outcome

The existing React app now runs against the FastAPI application in this checkout. I mapped the running OpenAPI schema, endpoint handlers, request and response models, database relationships, ingestion worker, and tests to the React routes and API clients. The frontend connects the application operations and both versioned health checks. The root API response remains the backend landing page.

The earlier React implementation expected numeric identifiers and a separate research-run API. I replaced those calls with the active UUID-based contracts, including repository-scoped chat and citation links to extracted chunks. The current single-account backend provides RAG and tool-using Agent modes. The earlier UI's research-run controls, archive actions, and repository descriptions depended on contracts absent from this checkout. This integration follows the active backend contract.

## Feature coverage

| Workflow | Delivered |
| --- | --- |
| Account and sessions | First-account signup, OAuth2 form login, current-user verification, protected routes, refresh-token rotation, one shared refresh for concurrent requests, and server-side logout |
| Repositories | Create, list, open, rename, delete, check readiness counts, and filter or sort the documents in each repository |
| Upload and indexing | Multipart uploads, drag and drop, duplicate counts, chunk strategy and sizing, live status, pause and failure details, and reindexing |
| Document inspection | Original preview and authenticated download, version and metadata, extracted text pagination, citation context, rename, and delete |
| Search | Search across repositories or selected documents, similarity and result limits, and links back to evidence |
| Embedding map | Rotatable projection, document filter, keyboard-accessible passage selection, explained variance, and passage navigation |
| Chat | Saved conversations, RAG and Agent modes, optional streaming, document scope, token updates, agent steps, citations, confidence reasons, markdown, tables, chart rendering, feedback, and Markdown export |
| Sharing | Create public links for an answer, conversation, or repository, set expiry, view usage, revoke links, and open read-only public views without signing in |
| System status | API health and dependency readiness, including the ingestion mode |

## Integration fixes

- The Vite proxy now preserves `/api/v1`. The frontend defaults to that base and supports an explicit API origin at build time.
- Removed an invalid SQLAlchemy relationship on the repository model. It prevented the ORM from initializing and blocked database-backed requests.
- Serialized initial account creation on PostgreSQL, so concurrent setup requests create one installation account.
- Added bounded passage navigation to the existing chunks endpoint and preserved citation-neighbor lookup.
- Preserved a configured chunk overlap of zero and normalized explicit PostgreSQL driver URLs for both FastAPI and Alembic.
- Updated chat activity timestamps when answers are committed, validated that feedback targets an assistant answer, and cleaned up in-flight Agent work when the stream is closed.
- Updated the backend test fixtures for username-based, single-account auth. Replaced assertions for retired application routes with checks for the current session and resource behavior. Updated CI paths and commands for `frontend-react` and added a browser journey against a real test database.

## Review

No findings.

I ran the requested read-only review against a pre-edit snapshot because the workspace had no Git metadata. During development and review I corrected three integration issues. A passage offset outside PostgreSQL's integer range now receives a validation response. The chat UI offers a stop control for streaming answers, where disconnecting can cancel the active Agent task. Logout now waits for the server to acknowledge revocation before reporting success.

## Verification

- React TypeScript build, production bundling, and Oxlint passed.
- Ruff passed. The backend suite finished with 921 passed and one live Gemini test skipped.
- Alembic upgraded a fresh PostgreSQL database with pgvector using an explicit async database URL.
- The browser test exercised signup and login, refresh and logout, repository and file operations, inline indexing and reindexing, downloads, scoped search, embedding navigation, saved conversations, RAG streaming, Agent streaming, nonstreaming chat, feedback, Markdown export, share management, anonymous views, revocation, and system readiness.
- The local browser run used deterministic mock AI, OCR, and embedding providers, local file storage, and inline ingestion. The hosted frontend origin, live AI and OCR providers, object storage, and a live Celery worker were outside that browser run. The Gemini live test requires a provider key.

See [README.md](README.md) for local setup, test commands, and deployment routing.
