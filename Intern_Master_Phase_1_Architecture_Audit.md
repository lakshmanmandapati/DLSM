# Intern Master · Phase 1 Document Intelligence architecture audit

**Audit date** 8 December 2026  
**Scope** Static review of the current checkout, from upload and extraction through search, Groq, and React.

The existing application already provides owner-scoped document storage, versioned page text, and a durable PostgreSQL extraction worker. Its question-answering path runs a single keyword search and sends at most ten excerpts to Groq. The main architectural change is to build **versioned document understanding on the persisted pages** and add **a bounded research executor** that can choose between search, direct reading, and exhaustive enumeration. Existing OCR remains the extraction boundary. PostgreSQL can support the first implementation.

## A. Repository verification

| Item | Verified state |
|---|---|
| Working directory and Git root | Both resolve to `/Users/lakshmanmandapati/Local/Intern Master` |
| Branch and commit | `main`, tracking `origin/main` in local Git status. HEAD is `396b823d1a065b72108478f8d2d8e29b1810c5d5`. |
| Working tree at entry | Dirty. Porcelain status reported 20 modified paths, 27 deleted paths, four staged renames with working-tree deletions, and 64 untracked files. Existing changes include a backend package reorganization, the React Intelligence page, and expanded tests. |
| Audit baseline | The files on disk, including the untracked replacement modules. HEAD alone does not contain the architecture described here. |
| Instructions applied | Root `AGENTS.md`, project guidance in `.github/copilot-instructions.md`, and the Phase 1 brief. Relevant constraints include page-based PDF routing, preserving `INTELLIGENT_OCR_ENABLED`, API compatibility, and approval for PostgreSQL access and migrations. |
| Scope verification | Application files, tests, schema, dependencies, and Git state were left as supplied. The final porcelain status matched the entry status. |

## B. Existing architecture

### Ingestion and library

```mermaid
flowchart TD
    REACT["React upload and library"] --> API["Authenticated FastAPI routes"]
    STREAMLIT["Streamlit"] --> API
    API --> IMPORT["Shared importer and readers"]
    CLI["CLI"] --> IMPORT
    IMPORT --> FILES["Managed original files"]
    IMPORT --> DB["PostgreSQL catalogue, versions, jobs and pages"]
    DB -->|"Claim pending job"| WORKER["Extraction worker"]
    FILES -->|"Read managed version"| WORKER
    WORKER --> EXTRACT["Page extractor and PDF classifier"]
    EXTRACT -->|"Pages requiring OCR"| OCR["Tesseract or intelligent OCR"]
    OCR --> EXTRACT
    EXTRACT -->|"Page results"| WORKER
    WORKER -->|"Commit page upserts and completion"| DB
    API -->|"List, detail, status and pages"| DB
```

The CLI and Streamlit provide alternate entry points. Streamlit uses the HTTP client and API. The CLI uses the shared importer and catalogue directly. The catalogue also supports an explicit legacy JSON path. The authenticated React/API flow uses PostgreSQL. Raw files are managed on the filesystem and extracted text is saved in PostgreSQL. Persisted pages become searchable immediately after the worker transaction commits.

### Current Document Intelligence request

```mermaid
sequenceDiagram
    participant R as React
    participant A as FastAPI
    participant P as PostgreSQL
    participant G as Groq
    R->>A: POST /documents/ask with bearer token and question
    A->>P: Resolve session and find owned latest-version page matches
    P-->>A: Ranked page rows
    alt No passages
        A-->>R: Insufficient evidence and empty sources
    else Passages found
        A->>G: Question, excerpt text and JSON schema
        G-->>A: Answer and insufficient-evidence flag
        A-->>R: Parsed result and backend-built source list
    end
```

The separate `POST /documents/search` route invokes the same retrieval function and returns ranked passages directly. Section E describes the request and evidence contracts.

## C. Existing module inventory and ingestion lifecycle

| Responsibility | Evidence in the checkout | Behavior and dependencies |
|---|---|---|
| Authentication | `document_agent/auth/service.py:90`, `:116`, `:138`, `:159`, `:183`. `document_agent/api/application.py:210`, `:224`, `:313`. | `register_user` hashes passwords with Argon2id. `login_user` issues an opaque bearer token and stores its SHA-256 hash in `user_sessions`. `authenticate_token` checks expiry and revocation. `get_current_principal` derives owner identity server-side. |
| Upload and original files | `document_agent/api/application.py:648`, `document_agent/documents/importer.py:117`, `:138`, `:277`, `:342`. `document_agent/documents/file_storage.py:8`, `:29`, `:57`. | `upload_document` accepts multipart files. `import_uploaded_file` strips path components, stages bytes, and calls `import_file`. It validates the reader, computes SHA-256, checks ownership-scoped duplicates under an advisory lock, and copies to managed storage. A second locked duplicate check precedes persistence. Failure cleanup checks file references before removing a copy. |
| Format parsing | `document_agent/documents/readers.py:27`, `:48`, `:64`, `:68`, `:85`, `:111`. | `ReadResult(content, page_count)`. TXT and Markdown read UTF-8. CSV uses Python's strict CSV reader, then flattens rows to comma-joined text for `read()`. PDF import uses `pypdf.PdfReader`, inspects selectable text, and accepts readable PDFs with no selectable text for later OCR. Supported extensions are PDF, TXT, MD, and CSV. Standalone images and other suffixes are rejected. |
| Catalogue, library, and preview | `document_agent/documents/catalogue.py:305`, `:351`, `:375`, `:411`, `:430`, `:512`. `document_agent/db/postgres_catalogue.py:72`, `:94`, `:111`, `:152`. `document_agent/documents/content_preview.py:26`. | The catalogue delegates to PostgreSQL by default. Owner-filtered queries support library/detail, latest-version job status, and full extracted text in bounded page batches. The detail preview rereads the managed original and caps its displayed text at 1,000 characters. It is independent of persisted extraction. |
| Job creation | `document_agent/db/postgres_catalogue.py:25`, `:34`, `:223`, `:341`. | `insert_document` allocates the owner-visible document number under a user row lock. It commits the document, version 1, and one pending job together when the version is owned and has managed storage. `add_version` applies the same enqueue rule to new versions. |
| Background execution | `document_agent/processing/worker.py:131`, `:199`, `:248`, `:379`, `:419`, `:435`, `:477`, `:539`. | `run_worker` polls, recovers expired leases, and claims the oldest eligible row with `FOR UPDATE SKIP LOCKED`. Claims commit before file I/O. A heartbeat renews the claim. Failures retry with persisted eligibility and exponential backoff capped at 30 seconds, or enter a terminal failed state. Defaults are a five-minute lease, five-second idle polling, and three attempts via `DOCUMENT_PROCESSING_MAX_ATTEMPTS`. |
| PDF classification and native extraction | `document_agent/processing/pdf_classifier.py:13`, `:36`, `:130`, `:138`. `document_agent/processing/page_extractor.py:200`, `:440`, `:553`. | `extract_document_pages` delegates PDFs to `_extract_pdf_pages`. `PDFPageClassifier` uses native text, image and visual signals to route digital, scanned, mixed, ambiguous, blank, or unreadable pages. Native output uses pypdf. Page routing and classifier reason codes concern extraction method. |
| OCR | `document_agent/processing/page_extractor.py:105`, `:405`. `document_agent/processing/worker.py:94`, `:477`. `document_agent/ocr_engine.py` and `document_agent/ocr/engine.py:72`. | PDFium renders pages. The worker reads `INTELLIGENT_OCR_ENABLED`, which defaults to false, and preserves legacy `pytesseract.image_to_string` when disabled. The intelligent path runs `IntelligentOCREngine.process` with the standard profile and uses the existing analysis, preprocessing, and recognition modules. OCR-selected pages use OCR text as their final output. |
| Extraction persistence | `document_agent/processing/page_extractor.py:51`, `:447`, `:468`, `:510`, `:588`. `document_agent/processing/worker.py:276`, `:296`, `:337`. | `PageExtractionResult` contains a one-based page number, nullable text, status, and optional error capped at 500 characters. Non-PDF content uses one logical page. `complete_job` claim-checks, upserts `extracted_pages`, rechecks the lease, and commits job completion together with the pages. Unreadable pages can coexist with a completed job. |
| Retrieval, answer, and sources | `document_agent/processing/retrieval.py:89`, `:144`. `document_agent/processing/answer_generation.py:101`, `:129`. `document_agent/api/application.py:420`, `:453`, `:474`. | `search_extracted_pages` ranks PostgreSQL page matches and returns `RetrievedPassage` objects. `generate_grounded_answer` sends their text to Groq. The API projects backend retrieval metadata into answer sources. |
| User interfaces | `frontend-react/src/App.tsx:12`, `frontend-react/src/pages/DocumentIntelligencePage.tsx:67`, `frontend-react/src/api/documents.ts:18`, `frontend/app.py`, `document_agent/api/client.py:66`, `main.py`, `document_agent/cli.py:124`. | React is the Intelligence client. Streamlit uses `DocumentAPIClient` for library operations. The CLI shares readers, importer, and catalogue code. |

**Durable handoff.** The upload-time `ReadResult.content` is transient. The importer persists file metadata and returns HTTP 201 after the document/version/job commit. The worker reads the stored version separately, resolves it under the managed directory, extracts outside its claim transaction, and durably commits page rows and completion. The right input for semantic processing is the committed page set for a particular `versions.id`. A skipped blank PDF page can have `status='extracted'` with null text, and an unreadable page can also have null text. Use readable nonblank text and record the coverage of skipped/unreadable pages when building profiles. The upload read and worker read are separate passes over the source. That repeated parsing is an ingestion cost to measure independently of semantic profiling. The queue has one extraction job per version and one claimed job per worker loop. Additional stages need their own scheduling and retry state before this pattern supports them.

## D. Database and storage architecture

All six tables and their relationships are defined in `document_agent/db/db_models.py:25`, `:55`, `:86`, `:106`, `:180`, `:233`, and `:310`. Each has an integer identity primary key. The repository migration chain is `alembic/versions/0001_initial_schema.py` through `0006_owner_document_numbers.py`, with the source head `0006_owner_document_numbers`. Deployments and their applied migration heads were outside the audit.

| Table | Actual fields beyond the primary key | Relationships, constraints, and access paths |
|---|---|---|
| `users` | `username VARCHAR(64)`, `password_hash VARCHAR(255)`, `created_at TIMESTAMPTZ` | Unique normalized username. One user has many sessions and may own many documents. |
| `user_sessions` | `user_id INTEGER`, `token_hash VARCHAR(64)`, `created_at TIMESTAMPTZ`, `expires_at TIMESTAMPTZ`, nullable `revoked_at TIMESTAMPTZ` | Cascades on user delete. Unique token hash and `ix_user_sessions_user_expires` on user and expiry. |
| `collections` | `name VARCHAR(150)`, nullable `description TEXT`, `created_at TIMESTAMPTZ` | Unique name. Documents optionally reference a collection. The collection row has no owner field. |
| `documents` | `name VARCHAR(255)`, `file_type VARCHAR(10)`, `file_size BIGINT`, nullable `sha256 VARCHAR(64)`, `imported_at TIMESTAMPTZ`, `status VARCHAR(20)`, nullable `page_count INTEGER`, `storage_path TEXT`, `owner_id INTEGER`, `owner_document_number INTEGER`, `collection_id INTEGER`, `description TEXT` | User and collection FKs use SET NULL. Index on owner. Unique storage path and unique pairs `(owner_id, sha256)` and `(owner_id, owner_document_number)`. Status values are available, archived, processing. Owner document number is a display identifier distinct from the global primary key. |
| `versions` | `document_id INTEGER`, `version_number INTEGER`, `file_size BIGINT`, nullable `sha256 VARCHAR(64)`, `imported_at TIMESTAMPTZ`, nullable `page_count INTEGER`, `storage_path TEXT` | Document deletion cascades. Unique `(document_id, version_number)`. Owns extraction job and page rows through their FKs. |
| `processing_jobs` | `version_id INTEGER`, `status VARCHAR(20)`, `attempt_count INTEGER`, `created_at` and `updated_at TIMESTAMPTZ`, nullable `started_at`, `completed_at`, `lease_expires_at`, `next_attempt_at TIMESTAMPTZ`, `claim_token VARCHAR(64)`, `error_summary VARCHAR(1000)` | Unique version FK with cascade. Pending, processing, completed, failed. Partial indexes `ix_processing_jobs_pending_created_at`, `ix_processing_jobs_pending_eligibility`, and `ix_processing_jobs_expired_lease`. Processing requires a claim token and lease. |
| `extracted_pages` | `version_id INTEGER`, `page_number INTEGER`, nullable `extracted_text TEXT`, `status VARCHAR(20)`, nullable `error_description VARCHAR(500)` | Unique `(version_id, page_number)` supports ordered page reads and upserts. Version deletion cascades. Status values are extracted, ocr_extracted, unreadable. |

**Format and indexes.** The canonical extracted content is plain PostgreSQL `TEXT` per version/page, with no persisted whole-document text, page layout, OCR coordinates or confidence, semantic category, structured facts, or sections. `file_type` describes the file format. `description` and `collection_id` are catalogue metadata. The ORM and checked-in migrations define no SQL `JSON`/`JSONB` columns, text-search vector, trigram or GIN content index, embedding store, or row-level security policy. Legacy JSON catalogue operations are file-based. Ownership comes from `documents.owner_id` and query predicates.

**Storage fit for the target.** Keep `extracted_pages.extracted_text` authoritative for citations. Add version-scoped fields to `versions` for a validated `JSONB` profile, schema/producer version, source-text digest, and intelligence lifecycle state. A profile can start with an open category/type, summary, entities, topics, section page ranges, and a small set of high-confidence sourced facts. Stable fields that drive common filters can be typed or indexed when usage warrants it. Keep arbitrary question-specific facts in research results. If frequently queried sections or repeated multi-valued facts require independent indexing, lifecycle, or pagination, evaluate relational rows at that point. The current documents and pages already provide joins and source anchors.

## E. Existing retrieval, Groq, and answer flow

### Retrieval

1. `DocumentSearchRequest` accepts a question of 1–500 characters and trims it, rejecting whitespace-only input. `_search_terms` casefolds, takes Unicode letter/number runs of two or more characters without underscores, removes fixed English stop words, deduplicates in input order, and takes up to 12 terms.
2. `search_extracted_pages` uses escaped, parameterized `ILIKE '%term%'` against `extracted_text`. Terms are ORed. The maximum version number per document determines the latest version, regardless of extraction availability. The query filters by authenticated owner, readable page status, non-null text, and any term match. It has no document ID, metadata, collection, or archive filter.
3. Match score counts how many distinct search terms appear on each page. Results sort by descending score, then ascending document ID and page number. There are up to ten pages globally, one excerpt per page. Each excerpt is capped at 500 characters around the earliest found term, with ellipses where clipped. There is no per-document balance, relevance threshold, frequency weighting, citation offset, or result pagination.
4. `RetrievedPassage` carries document ID and name, version ID, page number, excerpt, and score. Search returns these fields. The answer response projects out version ID and score. An unprocessed new version can hide the older version from this query. A page with multiple relevant sections gets only one excerpt.

Code references include `document_agent/processing/retrieval.py:19`, `:89`, `:99`, `:117`, `:144`, `document_agent/api/application.py:161`, `:420`, `:464`.

### Groq integration

| Concern | Verified implementation |
|---|---|
| SDK and configuration | Python `groq` declared `>=1.7.0` and locked at `1.7.0`. Lock also specifies `httpx 0.29.0` and `pydantic 2.14.4`. `answer_generation.py` calls `load_dotenv()` at import. `GROQ_API_KEY` is required and `GROQ_MODEL` defaults in code to `openai/gpt-oss-20b`. Blank values trigger a configuration error. |
| Client and budgets | A synchronous context-managed `Groq` client is created per answer attempt. `client.chat.completions.create` uses a 20-second configured timeout, zero SDK retries, temperature 0, and `max_completion_tokens=1024`. Input size is limited indirectly by the question and excerpt caps. No explicit input-token accounting, request-wide multi-call budget, concurrency limiter, or retry policy is present here. |
| Request and prompt | Module-local system prompt instructs the model to treat both question and passages as untrusted data, answer from those passages, return an insufficiency flag when needed, and omit citations. User message is JSON containing the question and passage text only. The request sends strict JSON Schema requiring `answer` and boolean `insufficient_evidence`, with additional properties disallowed at the provider schema level. |
| Response and errors | Takes `response.choices[0].message.content` and parses with `json.loads`, checking object shape, boolean flag, and a nonempty answer of at most 2,000 characters when sufficient. An insufficiency flag normalizes the answer to null. The local parser does not independently reject extra keys. Choice presence and finish reason are not checked explicitly. SDK timeout, 429, and auth/status/connection exceptions are translated. Status error logging emits the exception class, status, and optionally a short allow-pattern provider code. |

Code references include `pyproject.toml:11`, `uv.lock:435`, `:487`, `:1043`, `document_agent/processing/answer_generation.py:22`, `:69`, `:101`, `:129`. Provider model availability and live behavior were unverified.

### End-to-end contract and evidence behavior

| API endpoint | Request and response |
|---|---|
| `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Password registration and login, bearer-session revocation, and current account lookup. `application.py:313`, `:338`, `:366`, `:380`. |
| `POST /documents/upload` | Multipart `UploadFile` to HTTP 201 `UploadResult`. Unsupported suffixes return 415. Duplicate content returns 409. `application.py:648`. |
| `GET /documents`, `GET /documents/{document_id}` | Owner-scoped `DocumentSummary[]` and `DocumentDetail`. List accepts file type and a limit up to 100, without an offset or cursor parameter. Detail includes versions and a bounded preview. `application.py:396`, `:523`. |
| `GET /documents/{document_id}/processing-status` | Latest-version `ProcessingStatusResponse`. Exposes `not_queued`, `pending`, `running`, `completed`, or `failed`. `application.py:555`. |
| `GET /documents/{document_id}/pages` | Latest-version `ExtractedPagesResponse` with `total`, `offset`, `limit`, and ordered page rows. Default limit is 50, maximum is 100. Page errors are rendered from fixed API messages. `application.py:602`. |
| `POST /documents/search`, `POST /documents/ask` | Both accept `DocumentSearchRequest`. Search returns `DocumentSearchResponse`. Ask returns `DocumentAnswerResponse`. `application.py:420`, `:453`. |

- **Submission.** Protected `/intelligence` renders `DocumentIntelligencePage`. `handleSubmit` trims and validates, clears stale state, and submits with the current access token. Ctrl/⌘ + Enter calls the same form submission. `askDocuments` uses `apiRequest` to POST `{question}` and attach the bearer token. The client defaults to `/api`, which Vite proxies and rewrites in development. React session state uses `sessionStorage`.
- **Backend.** `get_current_principal` resolves the bearer session. `ask_documents` searches with the principal's user ID. With no passages it returns HTTP 200, a null answer, `insufficient_evidence: true`, and an empty source array, without invoking Groq. Otherwise it builds sources from retrieval and calls Groq once. A model insufficiency result can still return candidate sources. Auth failure maps to 401, request validation to 422, provider failures to 502, missing configuration/rate limits and catalogue failures to 503, and provider timeout to 504.
- **Evidence.** An answer source is `{document_id, document_name, page_number, passage}`. Sources are copied from authorized query results, giving provenance for the excerpts. Every retrieved excerpt can be returned even if it contributed nothing to the answer. The code does not map claims to passages, verify support for model statements, or measure corpus coverage. There is no success enum beyond the insufficiency flag and HTTP errors.
- **Rendering.** React handles network and HTTP failures, shows a generic spinner during the one request, and renders the answer as plain text with preserved whitespace. `SourcePassage` expands excerpt text and shows document name and page number. It has no link to the document view or exact version/page. Types live in `types/document.ts`. The standard detail page already demonstrates polling, abortable calls, and page pagination.

Code references include `frontend-react/src/App.tsx:14`, `frontend-react/vite.config.ts:6`, `frontend-react/src/context/AuthContext.tsx:22`, `frontend-react/src/api/client.ts:71`, `frontend-react/src/api/documents.ts:18`, `:58`, `:69`, `frontend-react/src/types/document.ts:79`, `frontend-react/src/pages/DocumentIntelligencePage.tsx:13`, `:38`, `:77`, `:210`, `frontend-react/src/pages/DocumentDetailPage.tsx:203`, `:301`, `document_agent/api/application.py:187`, `:224`, `:246`, `:464`.

## F. Capability assessment

| Target capability | Readiness | Existing foundation and gap |
|---|---|---|
| Extract native/OCR and persist pages | Implemented in code | Page routing and durable text exist for supported formats. Layout, tabular geometry, and OCR confidence are outside the persisted contract. |
| Understand document category, topics, sections, and entities | Missing | Extracted text and catalogue metadata are available. Classification currently selects a PDF extraction method. |
| Index contextual knowledge and discover documents | Partial | Owner-filtered metadata and keyword page search exist. There is no document profile, semantic routing, or content search index. |
| Understand query intent and validate a research plan | Missing | Request validation and keyword generation exist. No plan, scope model, strategy, or execution budget contract exists. |
| Target documents and read specific pages | Partial | Detail and latest-version page listing support direct reads. Research needs owner-scoped pinned versions, selected pages, and explicit scope filters. |
| Enumerate an owned corpus exhaustively | Partial | Catalogue listing and ordered pages exist. Catalogue lacks cursor/paging or a stable version manifest. Search caps results at ten and cannot establish corpus coverage. |
| Extract structured fields across documents and compute results | Missing | CSV has a row iterator at ingestion. Persisted data and current answer contracts are text. Research needs typed values, sourced extraction, and deterministic filtering/calculation. |
| Iterate and track research coverage | Missing | One retrieval step and one model call. No progress, step results, coverage, or result pages. |
| Generate concise, evidence-prompted answers | Implemented in code | Backend builds candidate sources and returns insufficiency. Live performance and answer quality were outside this audit. |
| Validate claims and support partial or structured answers | Partial | Excerpt provenance and basic model output checks exist. Claim-level support, structured rows, comparisons, and partial-completeness contracts are missing. |
| Verify deployed schema, search plans, capacity, or model output | Unverified | Static review establishes repo intent. These need separately authorized runtime verification. |

## G. Component reusability assessment

| Disposition | Component | Proposed use |
|---|---|---|
| Retain unchanged | Importers, readers, original-file storage, page extractor, PDF classifier, OCR facade/engine, bearer authentication | Keep existing file handling, extraction output, and auth rules as the foundation. |
| Reuse | PostgreSQL, SQLAlchemy session factory, document/version/page relationships, current source and answer envelope | Use existing identity, storage, and transactional boundaries. Preserve legacy endpoint shapes for existing clients. |
| Extend | `postgres_catalogue.py`, `retrieval.py`, `db_models.py`, `worker.py` | Add owner-required version/catalogue reads, scoped keyword search, profile fields, and independent profile scheduling. |
| Refactor | Groq transport in `answer_generation.py` and the orchestration in `ask_documents` | Share one typed provider boundary and keep task prompts separate. Move query execution out of the HTTP adapter as multiple steps are introduced. |
| Introduce | Document profile builder, research planner/executor, validation and coverage contracts | These responsibilities have no existing equivalent. Use typed Python orchestration and established dependency/test patterns. |
| Extend | React Intelligence client and detail navigation | Add structured tables, coverage and partial states, actual research progress, and deep links to authorized version/page evidence. |

## H. Architectural gaps and constraints

| Gap | Consequence | Design response |
|---|---|---|
| No semantic handoff after extraction | Queries reason over excerpts and repeat document interpretation. | Schedule version-scoped understanding from committed page rows. Validate and reuse profiles. |
| Search scope is implicit and capped | A missing hit can reflect vocabulary, truncation, unreadable content, or a version awaiting extraction. A list or aggregate can appear complete with incomplete evidence. | Distinguish ranked discovery from enumerable scope. Snapshot authorized source versions and expose evaluated, unreadable, skipped, and budget-limited coverage. |
| Retrieval query groups versions across documents and uses leading-wildcard comparisons | Cost grows with candidate pages and term count. The current indexes mainly support ownership, version/page identity, and jobs. | Measure owner-scoped queries and plan changes on representative synthetic volumes. Push ownership and other filters into candidate selection. Consider PostgreSQL full-text or trigram indexes upon observed need. |
| Search and page detail default to latest version | A new upload/version can change the text associated with a displayed page number. | Carry exact `version_id` and page/span identity through evidence, navigation, cache keys, and validation. Make latest vs latest-readable policy explicit for new workflows. |
| Long provider calls sit inside the synchronous ask path | The request-scoped session can retain its read transaction while waiting on Groq. Multi-step execution would hold scarce resources longer. | Materialize evidence/owner identity with short database sessions. Set deadlines and concurrency limits. Use a durable research-run path for workloads that exceed the synchronous budget. |
| One stage per extraction job and no profile revision | Retrying semantic work inside extraction could reread originals, repeat OCR, and exhaust extraction retries. | Keep separate intelligence state and retry policy. Make profile writes idempotent and conditional on the lease and source fingerprint. |
| Prompt guard is advisory and citations are result-level | Untrusted source text can influence outputs. Candidate citations cannot establish each claim or field. | Treat text and model output as untrusted, allow only validated operations, verify cited spans, and preserve unsupported/conflicting-value statuses. |
| Managed files require the configured local storage path | Separate API and worker hosts would require common access to originals. Profile jobs can work from PostgreSQL pages. | Keep current storage and confirm shared access if deployment topology changes. |

## I. Codebase-aligned target architecture

### Ingestion and contextual index

Use the `complete_job` transaction as the scheduling boundary. In the same transaction as page persistence and extraction completion, mark the version eligible for profiling when it contains usable text. Record a distinct terminal reason when there is no readable text. A later polling cycle reads the committed pages with a short session, runs bounded semantic processing, then publishes the validated profile in a new transaction. Track extraction and intelligence state separately in the code and API. Keep current extraction status and page payload semantics.

Start with proposed fields on `VersionModel`: `intelligence_status`, a small `intelligence_profile JSONB`, a schema/producer revision, source-text fingerprint, timestamps, and the claim/attempt/retry fields required for durable scheduling. Index eligible work and expired leases once the migration is designed. Use the existing worker entry point and reuse the claim-token, lease, backoff, and conditional-write patterns where shared code stays simple. Keep a fair schedule or an independently configured worker invocation if profile work starts competing with extraction. A dedicated job/history table becomes warranted if multiple independent jobs, concurrently active profile revisions, or durable research runs are required. The existing unique `processing_jobs.version_id` and latest-status joins keep their extraction meaning.

Build profiles from page batches and place explicit limits on sampling, chunk sizes, aggregation, and calls. Validate model outputs against a typed schema and store an open category with an unknown option, summary, topics, entities, available information, section ranges, and a limited set of sourced facts. Capture which pages were profiled. Key freshness by version, normalized page text digest and producer/schema revision, with model and prompt revision available for reproducibility. Permit bounded backfill of owned, readable persisted versions. Existing versions without page rows need an explicit, separately scheduled extraction backfill if their managed files are present. Ownerless versions remain ineligible for tenant research.

### Query understanding, planning, and research

| Layer | Proposed code boundary | Inputs and responsibilities |
|---|---|---|
| Document Understanding Engine | New `document_agent/processing/document_understanding.py` | Builds the typed profile from owned version/page input. Works with persisted text, reports coverage and provenance, and uses the shared provider client. |
| Contextual Knowledge Index | Extend `document_agent/db/db_models.py`, `document_agent/db/postgres_catalogue.py`, and `document_agent/processing/retrieval.py`. A future Alembic revision adds required fields/indexes. | Owner-scoped profile and metadata lookup, current or pinned versions, literal/keyword retrieval, and authorized direct page reads. Begin with selective typed filters and keyword search. Let measurements govern additional GIN/FTS/trigram indexes and whether semantic vector retrieval is useful. |
| Query Understanding and Planning Engine | Start in new `document_agent/processing/research.py` with typed plan models | Derives intent, requested scope, output form, and a permitted strategy. Use explicit inputs for known document scope and simple deterministic routing where possible. Validate any model-proposed steps, types, filters, and bounds server-side. |
| Intelligent Research Engine | Same `research.py` initially, using catalogue and retrieval operations | Runs a bounded set of operations: discover documents, enumerate an authorized manifest, read pinned page ranges, search within scope, extract requested fields, and perform typed calculations. Keep follow-up retrieval bounded by an overall deadline and step/document/page/LLM budgets. |
| Evidence Validation and Answer Intelligence | Extend `document_agent/processing/answer_generation.py` and introduce a focused evidence module when claim/span handling is shared | Validate source references and field values, assemble result rows with provenances, track missing/ambiguous evidence, and provide concise synthesis from accepted results. Preserve the existing fast-answer path and HTTP mapping while rolling out richer results. |

Prefer ordinary Python control flow and typed commands. The plan schema can express permitted filters and operations. Authorization comes from the authenticated principal and SQL queries binding owner, document, version, and page together. The model receives only the inputs needed for its task and never executes SQL, selects an owner, or obtains a callable tool surface.

Use keyword retrieval for topical discovery, direct reads for selected versions, and a pinned manifest with keyset pagination for exhaustive work. A manifest records the scope eligible at the start. Page reads and result delivery still recheck ownership. For a field requested across many documents, extract a typed value with missing/ambiguous/conflicting distinctions per document using targeted pages and a bounded fallback. Compare, count, group, and sum in Python or via explicit SQLAlchemy statements over validated data. Enforce units, dates, and currency comparability before aggregation. Preserve unknown values so they cannot silently become zero or disappear from coverage.

### Provider and evidence integration

Extract shared Groq client setup, strict structured requests, response guards, redacted logging, and error classification into a proposed `document_agent/processing/llm_client.py` when profiling introduces a second caller. Reuse a lifecycle-managed client in each process where appropriate. Keep separate prompts and local schemas for profiles, plans, evidence extraction, and synthesis. Set input and completion budgets per task, and cap total calls and concurrency per run and per owner. Keep retry policy explicit at the orchestration boundary. Reuse established typed errors, distinguish transient provider failures from invalid output, and avoid duplicate profiling on retries or concurrent claims.

Assign backend-generated evidence IDs to canonical text spans. Each anchor should include, at minimum, document ID, exact version ID, one-based page number, and verified character span or exact quote in persisted page text. Validate membership in the run's authorized evidence and reconstruct the quote server-side. Map each factual result or structured cell to those IDs. Apply deterministic type, range, unit, and arithmetic checks. Treat weaker semantic support and conflicts as unresolved or partial. Verified quote provenance alone does not prove entailment. Use coverage counters to distinguish a top-ranked search answer from an exhaustive answer over a defined corpus.

### API, frontend, and operations

- **Compatibility.** Keep `POST /documents/search` and `POST /documents/ask` behavior and required response fields available for existing clients. Add a distinct research contract for `complete`, `partial`, and `insufficient_evidence` results with structured rows, claim citations, and evaluated/eligible coverage. Keep execution states such as queued, running, and failed distinct from result status. Add owner-checked version/page navigation while preserving the existing latest-page endpoint as its default.
- **Progress and large results.** Use synchronous execution for small bounded requests. Introduce an owner-scoped run ID, status and paged results when genuine asynchronous execution or large-result retention requires it. Build progress from backend events such as scope fixed, documents evaluated, validation begun, and result ready. Poll first using the detail page's established abortable fetch pattern. Persist durable events or introduce streaming when the product needs event replay or lower-latency updates.
- **Caching and scaling.** Reuse profiles across questions. Use run-local reuse for excerpts and extractions, and defer cross-run answer caching until warranted. Any persistent cache needs owner, scope/version manifest, normalization/model/schema revisions, and current permission checks. Batch page/profile reads, apply fair backfill limits, inspect database plans after approval, and keep structured data and question excerpts out of operational logs. Track queue age and retries, per-stage latency and token use, and incomplete-coverage reasons.
- **Future files likely to change.** `document_agent/processing/worker.py`, `retrieval.py`, and `answer_generation.py` in that directory. `document_agent/db/db_models.py`, `postgres_catalogue.py`, and a new `alembic/versions/` revision. `document_agent/api/application.py` and `frontend-react/src/pages/DocumentIntelligencePage.tsx`, `api/documents.ts`, `types/document.ts`, and `pages/DocumentDetailPage.tsx` within the frontend source. New module names in this section are proposals.

## J. Recommended implementation roadmap

| Phase | Objective and scope | Reuse and expected change | Technical acceptance criteria |
|---|---|---|---|
| 2 · Owner-scoped reads and evidence | Add reusable owner-required document/version enumeration, pinned page reads, bounded scoped retrieval, and canonical evidence IDs. Define version selection and coverage semantics. | Extend the catalogue and keyword retriever. Reuse SQLAlchemy, document/page identities, and legacy endpoint tests. | Cross-owner, ownerless, and mismatched version/page reads are rejected. Enumeration has stable ordering and can visit the full declared scope. Quotes round-trip to canonical text. Existing endpoint contracts pass regression checks. |
| 3 · Understanding and index | Add version profiles, durable profile scheduling and retry, the shared Groq boundary, and bounded backfill for readable extracted versions. | Reuse committed page rows and worker claim, lease, recovery, and upsert patterns. Add approved version fields/status and targeted indexes. | One valid profile is published per source revision under concurrent workers. Stale leases/writes are rejected. Partial/no-text and retry paths are recorded. Existing OCR and page/status tests still pass. Backfill uses existing pages when present. |
| 4 · Research and answer validation | Implement typed planning, bounded orchestration, direct read and enumeration strategies, dynamic field extraction, deterministic calculations, claim citations, and coverage reporting. | Build on Phase 2 evidence/ownership tools and Phase 3 profiles and provider client. Keep legacy ask behavior accessible. | Invalid plans never dispatch. Request and tenant budgets hold. Unsupported references fail validation. Exhaustive and partial statuses match coverage. Typed comparisons and aggregates handle missing data and unit conflicts. |
| 5 · React and operational scale | Deliver structured output, version/page evidence navigation, progress and pagination. Add durable owner-scoped research runs if load and result retention warrant them. | Extend FastAPI schemas and React API/client patterns. Reuse current authenticated routing, polling, and error states. | Legacy clients still work. Research statuses and progress reflect backend state, results paginate consistently, and citations resolve the correct version. Approved load checks establish query plans, backfill fairness, and error/latency behavior. |

### Verification baseline for later phases

- **Isolated Python tests.** `pyproject.toml:30` adds the repo root to pytest's import path. Pytest discovers both pytest functions and existing unittest cases. `tests/test_page_extractor.py:305` and `:440` demonstrate synthetic PDFs and monkeypatched OCR seams. `tests/test_worker_ocr_config.py:86` injects the extractor and verifies worker routing. Use similar isolated cases for profile validation, orchestration budgets, evidence spans, and coverage.
- **API and LLM mocking.** `tests/test_api.py:88` uses FastAPI `TestClient`, temp incoming/managed directories, and tagged-record cleanup. `_mock_groq` at `:231` replaces the SDK client and captures calls/config. Existing tests cover upload, auth, ownership, ranking, latest-version selection, no-call on empty retrieval, insufficient evidence, and provider errors. Use fixtures with synthetic document types and mock every provider task. Add tests for malformed structured output and validated backend event transitions.
- **Database and workers.** `tests/test_api.py:44` and `tests/test_postgres.py:86` require PostgreSQL 18, check both configured and actual database name `document_library_test`, and apply Alembic to that database. Tests use scoped cleanup. Worker integration tests cover independent claims, stale leases, retry recovery, atomic page persistence, and traversal checks, including `tests/test_postgres.py:1436`, `:1520`, `:1582`, `:1664`, and `:1930`. For future phases, test migration/backfill with older versions and profile-job idempotency and isolation. Database tests and migrations require repository approval.
- **React.** `frontend-react/package.json` defines Oxlint and a TypeScript/Vite build. No frontend test script or automated UI suite was found in the inspected React project. Future checks can use the existing lint/build plus focused contract/rendering checks for partial results, source navigation, and progress. Business UAT remains with the project owner.

## K. Audit summary

- **Confirmed.** Durable content is plain text stored per version/page. The current answer path is a bounded lexical page search followed by one Groq completion. Its source list is assembled by the API from retrieval metadata.
- **Recommended.** Attach independent semantic processing to committed extraction, store a small versioned profile in PostgreSQL, and expose owner-scoped version/page reads to a bounded Python research executor. Add exact evidence anchors and coverage before using the new path for exhaustive answers or aggregations.
- **Open decisions.** Define how new research handles latest-but-unreadable versions, archives and collection scope, and how long historical research results remain available. Choose backfill volume, per-owner budgets, and the threshold for durable async research after measuring representative workloads. Verify model/schema support and rate limits before selecting per-task models. Decide whether section or fact indexing warrants dedicated rows based on measured query patterns.
- **Limitations and preservation.** This audit inspected source and tests only. It did not run tests, connect to PostgreSQL, apply migrations, inspect secret-bearing environment files, install dependencies, or make external Groq calls. Runtime behavior, production schema, query plans, OCR accuracy, and answer quality were outside the audit. The report is the only deliverable. No implementation phase was started.

