# Development commands

Run these commands from the repository root after setting up Python,
PostgreSQL, and Tesseract. See the [project setup](../README.md#environment-setup)
for installation and database configuration.

## Start the application

Run these commands from the repository root. Install the locked dependencies
and use the PostgreSQL 18 and Tesseract setup in the README.

```bash
uv sync --locked
npm --prefix frontend-react ci
tesseract --version
brew services start postgresql@18
```

Use the Homebrew command if PostgreSQL was installed that way and needs to be
started. In the local, ignored `.env`, set `DOCUMENT_LIBRARY_ENV=development`,
`POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, and
`POSTGRES_DEV_DATABASE`. Keep the separate `POSTGRES_TEST_DATABASE` set to
`document_library_test` for integration tests. Set `GEMINI_API_KEY`, `GEMINI_MODEL`,
and the shared allowances below before starting the API or intelligence worker.
Keep `INTELLIGENT_OCR_ENABLED` at the setting used for your current extraction workflow.

Check and apply the database migration before starting the services, then run
FastAPI, the extraction worker, the intelligence worker, and React in separate
terminals. Open the local URL printed by Vite and sign in.

```bash
DOCUMENT_LIBRARY_ENV=development uv run uvicorn document_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode intelligence
npm --prefix frontend-react run dev
```

Launch the terminal or Streamlit interface when needed.

```bash
uv run python main.py
PYTHONPATH="$PWD" uv run streamlit run frontend/app.py
```

The CLI also accepts direct commands to import files from `incoming/`, list
catalogue documents, and inspect a document by ID:

```bash
uv run python main.py import meeting-notes.txt report.pdf
uv run python main.py list
uv run python main.py inspect 4
```

## Check the database

```bash
uv run alembic heads
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.db.db_commands check
DOCUMENT_LIBRARY_ENV=development uv run alembic current
DOCUMENT_LIBRARY_ENV=development uv run alembic upgrade head
DOCUMENT_LIBRARY_ENV=development uv run alembic current
```

The repository head and final installed revision should both be
`0011_research_continuations`. Revision `0008_provider_quota` creates
the provider scope and reservation tables; later revisions add reusable
verified facts and durable research checkpoints.

## Process document intelligence

Apply the current schema before starting the updated workers. Revision
`0008_provider_quota` provides shared quota coordination, `0009_verified_knowledge`
stores reusable validated research facts, and `0010`–`0011` persist research
runs and continuations. The default worker performs extraction. Run an intelligence worker in
a separate terminal to profile committed pages independently of extraction.
It uses the existing `GEMINI_API_KEY` and `GEMINI_MODEL` settings.

```bash
DOCUMENT_LIBRARY_ENV=development uv run alembic upgrade head
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode intelligence
```

Use `--once` for one available job or `--max-jobs N` for a bounded run.
Each process handles one intelligence job at a time. Additional processes
share PostgreSQL leases. Use the same `DOCUMENT_INTELLIGENCE_MAX_ATTEMPTS`
value for every process (default 3). Profiles can be published with partial
source coverage caused by extraction gaps or profiling bounds. Provider and
validation failures keep the job incomplete. Admission deferrals restore
the claim attempt. Provider failures use bounded attempts and honor reset
information when available. Configuration errors fail immediately. After an
earlier batch succeeds, a deferral can wait for up to 65 seconds once per
batch while the worker holds its renewable lease. Requeued or interrupted jobs
start again from the canonical source because the current schema stores only
published profiles.

### Configure the shared Gemini allowance

Use the same PostgreSQL database and `GEMINI_QUOTA_SCOPE` in the API and every
intelligence worker that draws from the same provider allowance. The scope is
a non-secret identifier, for example `gemini-organization`. Reuse it across keys
and models that draw from the same allowance. A scope can coordinate processes
connected to its PostgreSQL database.

| Setting | Rolling allowance |
| --- | --- |
| `GEMINI_SHARED_RPM` | Requests per minute |
| `GEMINI_SHARED_RPD` | Requests per day |
| `GEMINI_SHARED_TPM` | Total tokens per minute |
| `GEMINI_SHARED_TPD` | Total tokens per day |
| `GEMINI_SHARED_ITPM` | Input tokens per minute |
| `GEMINI_SHARED_OTPM` | Output tokens per minute |

Set each applicable allowance to the capacity allocated to this installation.
Use zero for dimensions the installation does not coordinate, and set at least
one positive value. The first reservation records the allowances for the scope.
Later callers with different values receive a configuration error. To change a
recorded allowance, stop the callers in that scope and update their settings.
Using an authorized PostgreSQL session, reset the `allowances` column for that
scope to SQL `NULL`, then restart the callers to record the new settings. Keep
the existing reservation and cooldown rows.

Each process has four dispatch slots. PostgreSQL serializes admission per scope
and commits the reservation before any network request. Requests in flight,
confirmed use, and unknown use all hold capacity. Settlement keeps the greater
of the estimated reservation and reported usage; this is the locally charged
reservation, not actual provider usage or provider-reported remaining capacity.
Actual usage is separately available in response usage fields when Gemini returns
them, and remaining-capacity headers inform reset and cooldown decisions. An interrupted reservation
remains charged through the dispatch deadline, a five-minute grace period, and
the applicable rolling window. Cooldown updates retain the later reset time.
Unavailable coordination defers work before dispatch.

Provider calls retain task-specific completion caps: query understanding uses
1,536 tokens, research extraction 2,048, document profiling 4,096, answer
generation 1,024, and association review 1,536. Research source windows are
adapted to the configured input allowance. The per-request serialized-payload
ceiling is 8,192 bytes, and estimated input tokens carry a 25% plus 32-token
reserve margin. Query understanding and a later
extraction can still exceed one 8,000 TPM minute together, so the coordinator
preserves the cursor and waits for capacity rather than dropping required
structured output or forcing those stages into one window. Requests too large
for an empty window fail explicitly before dispatch. Completed batches persist
their execution cursor and validated records; an API restart resumes from that
checkpoint and retries only the unfinished batch.

### Prepare GPT-OSS token estimation

The locked `tiktoken` dependency provides the `o200k_harmony` encoding
definition. Download its vocabulary once during setup while network access is
available:

```bash
uv sync --locked
TIKTOKEN_CACHE_DIR="$HOME/.cache/data-gym" uv run python -c 'import tiktoken; print(tiktoken.get_encoding("o200k_harmony").name)'
```

This prints `o200k_harmony` and prepares the `o200k_base.tiktoken` vocabulary
under `~/.cache/data-gym/`. Set `TIKTOKEN_CACHE_DIR=~/.cache/data-gym` in the
application environment. Request processing reads only this prepared resource
and never downloads it. If the package or resource is unavailable, estimation
uses the offline heuristic. Harmony estimates include the structured schema, a
25% reserve margin and 32 framing tokens, but do not reproduce Gemini's
server-side formatting exactly.

## Backfill existing intelligence

Backfill previews eligibility by default. `--apply` schedules work for the
intelligence worker using the existing extracted text. Each invocation examines
at most the requested number of versions in ascending version ID order. Use the
reported `next_after_version_id` to resume the scan. Omit `--owner-id` only
for an operator-managed scan across owners. Use `--retry-failed` to requeue
failed versions after addressing their cause. The same option can refresh
older partial publications with recorded batch failures. A current profile
with bounded source coverage remains available through exact-version reads
and contextual discovery. Complete source coverage describes the pages
processed and carries no guarantee that every fact or record was extracted.

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode backfill --owner-id 17 --limit 50
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode backfill --owner-id 17 --limit 50 --apply
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode backfill --owner-id 17 --limit 50 --after-version-id 123 --apply
```

Replace the example owner and cursor IDs with values from your library.
Versions with missing extracted pages require separate extraction. Changes to
page text or extraction status invalidate both the stored profile and its search
representation. Ownership transfers clear the old publication and require
backfill under the new owner. Run backfill after changing the schema or
producer revision to queue outdated profiles. Those profiles are hidden from
contextual discovery until refreshed. Downgrading to `0006_owner_document_numbers` removes the
intelligence queue and profiles and retains documents, versions, and extracted
page text.

## Run Document Intelligence research

Use the **Document Intelligence** page in React. Research uses the
`0011_research_continuations` schema. Check the expected head without a database
connection with `uv run alembic heads`. Check the installed revision with
`DOCUMENT_LIBRARY_ENV=development uv run alembic current` and upgrade the
development database if needed. Follow repository approval requirements before
automated PostgreSQL access or migrations.

The API and background workers use `DOCUMENT_LIBRARY_ENV`, `POSTGRES_HOST`,
`POSTGRES_PORT`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, and the relevant
`POSTGRES_DEV_DATABASE` or `POSTGRES_TEST_DATABASE`. Research and intelligence
use `GEMINI_API_KEY`, `GEMINI_MODEL`, and the shared quota settings. Set optional `VITE_RESEARCH_POLL_MS` in
the React environment to change the one-second polling interval
(350–10,000 ms). Vite proxies `/api` to port 8000 in development.
`VITE_API_BASE_URL` can override the proxy prefix.

### Research operations

| Operation | Request and result |
| --- | --- |
| `POST /documents/research` | Submit a question of up to 500 characters. Optional fields are `document_ids`, `pinned_versions`, and `restrictions` with `collection_id`, `file_types`, or `exclude_archived`. A UUID `Idempotency-Key` enables safe submission retries. The response returns HTTP 202, a run ID, and a `Location` header. |
| `GET /documents/research/{run_id}` | Read execution status, answer status, available result pages, and the current revision. |
| `GET /documents/research/{run_id}/events?after=0&limit=64` | Read ordered activity events. Use `next_after` on subsequent requests. A flag indicates when older events have been dropped. |
| `GET /documents/research/{run_id}/results?page=1` | Read an existing validated result. Use `page=0` for the current cumulative preview. Reading a page rechecks its source scope and starts no research. |
| `POST /documents/research/{run_id}/continue` | Send the current `revision` to resume research when offered. |
| `POST /documents/research/{run_id}/next-page` | Send the current `revision` to prepare the next page from the already examined scope. Prepared pages remain available through the results route. |
| `POST /documents/research/{run_id}/cancel` | Send the current `revision` to cancel. An in-flight call can finish before cancellation is confirmed. Validated earlier results remain available while their sources are current. |
| `GET /documents/research/{run_id}/citations/{evidence_id}?page=1` | Resolve evidence to its owned document, exact version, and one-based extracted page. An optional character `offset` moves through the canonical page text. |
| `GET /documents/{document_id}/versions/{version_id}/pages/{page_number}` | Read a bounded text window from the requested owned version. Legacy document page routes retain their existing behavior. |

All routes require the current account session. Research continuation tokens,
ownership, and provenance stay on the API server. For stale sources or scope
changes, submit the question again. A run ID remains in the tab's session
storage for refresh and navigation. While a submission is awaiting
acknowledgement, the tab also retains the question, selection, and submission
key so it can replay the request if the connection drops. It clears the
pending submission when the API confirms receipt.

### Process and resource limits

Use one FastAPI process per installation and database environment on a single
macOS or Linux host. The API uses an advisory lock in the local temporary
directory to detect a competing research process on that host. Horizontal
replicas and multiple API workers are unsupported for research. The legacy
API and separate extraction and intelligence workers keep their existing
execution models. There is no separate research worker.

The coordinator runs up to two research tasks globally and one per account,
with up to eight tasks waiting. It retains up to 24 runs globally and eight
per account for 30 minutes from submission. Retained results have an 8 MiB
per-run and 48 MiB global accounting limit, with 128 recent events per run.
Capacity limits return controlled errors, and an oversized result can
interrupt a run with earlier validated pages still available. Expiry removes
the result and continuation. A short-lived owner-scoped expiry marker can
produce HTTP 410. Requests, activity, validated pages, source proofs, and
continuation cursors are persisted for restart recovery. The advisory lock still
requires one API process on one host; it does not provide cross-host coordination.

Each submission or explicit continuation runs up to two research batches
before offering another continuation. Recorded activity is emitted at real
planning, research, and validation boundaries. Result pagination consumes an
already projected continuation and does no new discovery or extraction. It
revalidates the source and reuses completed association decisions from the run.
The phase-level caps still apply, including 32 batches, 400 version entries,
4,000 records, and 30-minute continuation expiry. Research defaults are
14 steps, 20 documents, 160 pages, 12 provider calls, 2,048 output tokens,
90 seconds, and 250 results per batch. Extraction uses an 8,192 UTF-8 byte
request cap. Serialized plans use the legacy key `max_input_tokens_per_call`.
Answer validation defaults to 4,096 span checks, three provider calls,
12,000 input bytes per call, and 30 seconds.

Plain catalogue counts and listings can run without any model calls or canonical
page reads. Document-type lookup shows supported current classifications and
keeps unknown classifications visible. Fresh matching profiles can supply
structured facts with canonical verification. Extraction is bounded by page and text windows,
provider calls, and elapsed time. Manifest enumeration and extraction have
separate counters and share the research batch ceiling. There is no
load-dependent tuning of those limits. Useful follow-up measurements include
PostgreSQL scope revalidation cost and scheduling for SQL-only questions
versus extraction-heavy requests.

### Verify the integration

The synthetic API and scale tests use in-memory canonical sources and a fake
provider. The optional browser test uses Chrome or Chromium, the built React
assets, and the same real FastAPI research routes over loopback, with database
and model test doubles. Set `CHROME_BIN` if the browser is installed at a
non-default path.

```bash
uv run pytest tests/test_research_api.py -q -s
npm --prefix frontend-react run lint
npm --prefix frontend-react run build
RUN_RESEARCH_BROWSER_TESTS=1 uv run pytest tests/test_research_browser.py -q -s
```

With PostgreSQL test authorization, run the shared quota, exact-version, and
profile-backed integration tests against `document_library_test`. The fixtures
verify the database name and PostgreSQL major version and apply migrations to
that test database.

```bash
DOCUMENT_LIBRARY_ENV=test uv run pytest tests/test_postgres.py -k 'provider_quota or phase3 or answer_pipeline or research_api_reads_profile'
DOCUMENT_LIBRARY_ENV=test uv run pytest
```

### Check existing profiles

Upload an authorized test document. Check extraction in the document detail
view or `GET /api/documents/{document_id}/processing-status`. Check the
intelligence worker log for `outcome=published` and its coverage status.
Use the backfill dry run with your account ID to inspect existing versions.
Look at `already_current`, `already_queued`, `eligible`, and `requires_extraction`
and continue from `next_after_version_id` when present.

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -m document_agent.processing.worker --mode backfill --owner-id 17 --limit 50
```

Replace 17 with the ID returned by the signed-in `GET /api/auth/me` route.
Existing current profiles are compatible with this update. Use `--apply`
to queue eligible versions with usable extracted pages when needed. Versions
without extracted pages need extraction first. Use `--retry-failed` only
after resolving the relevant failure.

### Controlled React UAT

Use documents you are authorized to process and establish the expected answers
from their source pages before comparing results.

| Scenario | Check in React or the research response |
| --- | --- |
| Upload and extraction | Upload both a text-based and a scanned document. Check the extraction job, persisted page count, and extracted text. |
| Intelligence publication | Check the worker for publication and coverage. Confirm that a dry run subsequently counts the version as current. |
| Count and full listing | Ask for the library count and all documents. Compare the count and names with the authorized catalogue, including subsequent pages. Plain requests should dispatch zero provider calls. |
| Document-type discovery | Ask for two stored document types. Check classification labels and version IDs. Documents with missing or inconclusive classifications should show an unconfirmed match. |
| Targeted fact and multi-field extraction | Ask for one source-reported value, then a multi-field record. Check raw values, normalized values, exact citations, and whether a current profile avoided extraction for the scalar request. |
| Complete listing and filtering | Ask for all records matching a document-supported condition. Check filtered rows, documents remaining, and the verification status of record coverage. |
| Grouping and aggregation | Group a reported field and calculate a numeric total. Compare inputs and units against the sources. Expect a known subtotal or an undetermined value when inputs are incomplete or incompatible. |
| Comparison | Compare two selected versions. Check operand order, values, and source references. Typed arithmetic should add zero answer provider calls. |
| Summary and cross-document reasoning | Ask for a summary and a relationship between two named sources. Check each claim against its citations. Semantic drafting and review require two dispatches when association review is unnecessary. |
| Insufficient or interrupted research | Ask for unsupported information and inspect the evidence status. On a real deferral or partial run, continue and check that earlier records persist and finished work is reused. Check cancellation separately. |
| Citation verification | Open the cited page. Check document ID, exact version, page number, quote, and character offsets. Check that another account cannot open the result or citation. |

For diagnostics, use the run status, events, and selected fields from the
result in the browser Network panel. Record `research_statistics`,
`answer_provider_calls`, `coverage.research`, and limitation or error codes.
The worker log includes dispatches, deferrals, estimated input tokens,
reported token totals, and the number of usage reports. API-side provider
admission and outcome logs are available with application logging at INFO.
For a local UAT API terminal, use this command in place of the Uvicorn CLI
command above.

```bash
DOCUMENT_LIBRARY_ENV=development uv run python -c 'import logging, uvicorn; logging.basicConfig(level=logging.INFO); uvicorn.run("document_agent.api:app", host="127.0.0.1", port=8000, workers=1)'
```

Share the diagnostic counts and status codes only. The question, filenames,
quotes, and authorization headers can contain private information.

## Inspect OCR output for a PDF

Replace the sample path with your PDF. This prints a short excerpt per page
using the intelligent OCR engine for OCR-routed pages and requires no database
connection. [OCR guide](ocr.md)

```bash
uv run python - "/path/to/sample_scanned.pdf" <<'PY'
from pathlib import Path
import sys

from document_agent.processing.page_extractor import extract_document_pages

source = Path(sys.argv[1]).expanduser().resolve()
pages = extract_document_pages(
    source,
    import_dir=source.parent,
    intelligent_ocr_enabled=True,
)

for page in pages:
    text = page.extracted_text or ""
    print(f"Page {page.page_number} ({page.status}, {len(text)} characters)")
    print(text[:500] or "No text extracted")

print(f"\nTotal pages processed: {len(pages)}")
PY
```
