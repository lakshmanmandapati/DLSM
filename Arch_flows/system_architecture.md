# Document Assistant system architecture

The Ask page defaults to **RAG with streaming**. RAG loads recent chat messages, may rewrite the latest question for search, runs one scoped retrieval pass, and sends the original question and retrieved excerpts to the answer model. **Agent** is a separate mode selected under Answer options. It can search, list documents, read sections, verify source quotes, and calculate values from quoted evidence. Both modes use the same index built when the upload is processed.

The diagrams reflect the current checkout. A user-provided transcript referenced RAG with openai/gpt-oss-20b, but the original scan, deployed settings, rewritten queries and raw retrieval payloads are unavailable, so the exact cause of each individual turn remains unverified.

## Architecture changes in this checkout

- The upload and indexing path now includes selective vision analysis. Local layout detection and figure classification identify chart, diagram and formula regions; eligible figure crops go to the configured vision model, while formula crops can use local formula OCR. The generated captions are added to the document text before chunking and embedding, so existing RAG and Agent retrieval can find visual content without a separate query-time vision call.
- Agent mode now routes through a request-local evidence ledger. It assigns stable passage IDs, validates quoted source text and numeric claims, and supports bounded calculations before releasing an answer.
- Agent streaming buffers candidate text until validation completes. A correction attempt can repair a draft; failing that, independently validated claims can be returned as a partial answer.
- Reindexing copies the prior chunk generation into an archive so historical citations can still resolve to their original context. The active search index continues to use current chunks.
- Repository and document topic profiling was removed from ingestion and the API. The standalone `topic` chunking strategy remains available; it does not require the removed profiling worker.

## High level Mermaid architecture

```mermaid
flowchart TB
    U([User])

    subgraph Ingest["Upload and index"]
        UP["React Upload page"]
        ACCEPT["FastAPI validates files and saves pending records"]
        FILES[("Original bytes in local storage or S3")]
        Q["Celery via Redis, or inline queue"]
        EXT["Worker extracts native PDF text<br/>and page structure"]
        OCR["Configured OCR provider<br/>recognizes scanned or raster text"]
        LAYOUT["Local PP-DocLayoutV2<br/>detects page regions and boxes"]
        SELECT["Confidence and type filtering<br/>deduplicate overlapping regions"]
        CLASSIFY["Local CLIP zero-shot classifier<br/>screens generic figure/image crops"]
        VLM["Configured hosted VLM<br/>describes selected chart/diagram crops"]
        MATH["Local PP-FormulaNet OCR<br/>transcribes formula crops"]
        META["Record per-region status, bounds,<br/>confidence and provider token usage"]
        TEXT["Combine extracted text, OCR text,<br/>VLM descriptions and formula text"]
        CH["Build page-linked text chunks"]
        EMB["Embed chunks in batches and mark document ready"]
        UP --> ACCEPT
        ACCEPT --> FILES
        ACCEPT --> Q
        Q --> EXT
        FILES --> EXT
        EXT -->|"Selectable/native text"| TEXT
        EXT -->|"Page needs OCR"| OCR --> TEXT
        EXT -->|"PDF diagrams scope enabled"| LAYOUT --> SELECT
        SELECT -->|"Generic figure/image"| CLASSIFY
        SELECT -->|"Chart or diagram passes region threshold"| VLM
        CLASSIFY -->|"Chart or diagram passes CLIP threshold"| VLM
        SELECT -->|"Formula region and math OCR enabled"| MATH
        VLM -->|"Short searchable description"| TEXT
        MATH -->|"Recognized formula text"| TEXT
        OCR -.->|"OCR status"| META
        SELECT -.->|"Selected/rejected regions"| META
        CLASSIFY -.->|"Predicted class and confidence"| META
        VLM -.->|"Caption result and reported usage"| META
        MATH -.->|"Formula result"| META
        TEXT --> CH
        LAYOUT -.-> META
        CH --> EMB
    end

    subgraph VisionLimits["Vision behavior and limits"]
        GATE["Selective PDF vision: diagrams scope<br/>Layout confidence ≥ configured threshold<br/>Region confidence ≥ configured threshold<br/>CLIP threshold for generic figures"]
        BUDGET["Defaults: max 20 VLM caption attempts/document<br/>max 8 selected visual regions/page<br/>5 vision requests/minute; 2 retries<br/>256 output tokens per crop"]
        VISION_MODE["VISION_PROVIDER=off by code default<br/>.env.example selects Gemini<br/>legacy PDF and standalone image paths remain"]
        GATE --> BUDGET --> VISION_MODE
    end

    subgraph Data["PostgreSQL and pgvector"]
        IDX[("Documents, chunks and embeddings")]
        MEM[("Chat sessions and messages")]
    end

    subgraph Ask["Ask and answer"]
        WEB["React sends question, mode and optional file IDs"]
        API["FastAPI checks request, user and session"]
        HIST["Load recent chat messages"]
        MODE{"Requested mode"}
        REWRITE["RAG: rewrite eligible follow-up"]
        SEARCH["Shared retrieval: vector and optional keyword search"]
        GEN["RAG model: original question, history and numbered text excerpts"]
        AG["Agent model: question, history and tool schemas"]
        TOOL["Scoped search, list, section read, quote check or calculation"]
        LEDGER["Request-local evidence ledger<br/>stable citation IDs, verified quotes and calculations"]
        CHECK["Validate citations and numeric claims<br/>retry or recover supported partial claims"]
        FINAL["Score confidence and save both messages"]
        UI["Show answer, sources and confidence"]
        WEB --> API --> HIST --> MODE
        MODE -->|"RAG, default"| REWRITE --> SEARCH
        SEARCH -->|"RAG evidence"| GEN --> FINAL
        MODE -->|"Agent, selected by user"| AG
        AG -->|"Tool call"| TOOL
        TOOL -->|"Search documents"| SEARCH
        SEARCH -->|"Agent search evidence"| AG
        TOOL -->|"List, read, quote-check or calculate"| LEDGER
        LEDGER --> AG
        AG -->|"Candidate answer"| CHECK
        CHECK -->|"Correction request"| AG
        CHECK -->|"Accepted answer"| FINAL
        FINAL --> UI
    end

    U --> UP
    U --> WEB
    ACCEPT --> IDX
    CH --> IDX
    EMB --> IDX
    IDX --> SEARCH
    IDX --> TOOL
    MEM --> HIST
    FINAL --> MEM
    GEN -. "Live answer tokens" .-> UI
    AG -. "Live tokens and tool steps" .-> UI
```

Vision captions are generated during ingestion, then treated as ordinary extracted text for chunking and text embedding. At question time, retrieval sends text excerpts to the RAG or Agent model; it does not reopen the PDF page or call the VLM. Vision output is therefore searchable evidence, not a separate image index. The per-document caption budget is a cap on VLM attempts, not a token budget; provider-reported input/output token usage is recorded when available.

## What happens when the user presses Send

| Stage | Trigger and behavior | Scripts |
|---|---|---|
| Select a conversation | A chat session belongs to one user and one repository. Answer options can restrict the request to selected, completed files. The paperclip selects existing files. Upload uses a separate screen and endpoint. | [AskPage.tsx](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/AskPage.tsx:104>), [file selection](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/AskPage.tsx:438>), [create_chat_session](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:106>) |
| Submit the prompt | Enter or Send invokes the frontend send handler. It posts message, mode, optional top_k and optional document_ids to /api/v1/chat/sessions/{id}/messages/stream. Switching streaming off uses /messages and returns JSON. | [send handler](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/AskPage.tsx:327>), [ask.ts](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/api/ask.ts:19>), [client.ts](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/api/client.ts:38>), [ChatRequest](</Users/lakshmanmandapati/Local/Intern Master/backend/app/schemas.py:342>) |
| Authenticate and load context | FastAPI validates the request, authenticates the user, applies the configured chat rate limit and checks session ownership. Both endpoints call _answer_events. It loads up to six prior messages before flushing the new one. The history payload has roles and text. Previous citation IDs and tool steps remain on the saved messages. | [main.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/main.py:105>), [deps.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/deps.py:64>), [chat endpoints](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:414>), [_answer_events](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:266>), [build_history](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py:126>), [ChatMessage](</Users/lakshmanmandapati/Local/Intern Master/backend/app/models.py:272>) |
| Choose the execution path | The request's mode field decides the branch. RAG invokes rewriting and one retrieval pass. Agent invokes the tool loop. Writing an instruction in the question leaves the selected mode in place. | [mode selector](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/AskPage.tsx:445>), [mode branch](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:300>) |
| Rewrite the RAG search query | With rewriting enabled and a prior distinct user question, a short question, continuation opener or referring word like “those” or “there” can trigger a rewrite. The LLM uses recent messages to produce a standalone search query. The fallback on model call failure, mock or keyless mode can prepend the previous user question. | [rewrite rules](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/query_rewrite.py:40>), [rewrite execution](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/query_rewrite.py:79>) |
| Retrieve indexed evidence | Embed the search text and rank chunks by cosine similarity. If hybrid search is enabled, also run PostgreSQL English full text search and fuse the two rankings. Optionally apply a cross encoder. Return up to top_k passages, default five, within the user’s organization, session repository and optional file filter. Search requires completed documents with embeddings for the active embedding model. | [search](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py:25>), [embedding.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/embedding.py:98>), [reranker.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/reranker.py:35>), [ranking defaults](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/config.py:173>) |
| Generate the RAG answer | The search uses the rewritten query. The answer model sees the original user question, recent user and assistant text, the numbered excerpts retrieved for this turn and a system prompt asking for citations or an insufficient-evidence reply. | [RAG branch](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:338>), [system prompt](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/llm.py:47>), [prompt assembly](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/llm.py:185>) |
| Execute Agent tools | Pydantic AI gets the original question, recent history and seven tool schemas: search, list, section read, exact-phrase check, quote check, calculation and year-over-year calculation. Every operation is scoped using authenticated request context. Model requests, tool calls and passage collection have configurable limits; the defaults are 14, 32 and 60. The branch bypasses the separate RAG rewrite. | [tool registration](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:465>), [run_agent](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:638>), [limits](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/config.py:168>) |
| Validate, return and save | Agent answers pass citation and numeric checks before the text is released to the stream. Failed checks trigger a correction attempt; if that fails, independently validated claims can be recovered as a marked partial answer. Quick RAG still follows its own single-generation path. The API calculates confidence and commits both messages. | [evidence ledger](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/evidence.py>), [answer validation](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:539>), [commit and response](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:374>), [confidence.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/confidence.py:43>) |

### What triggers Agent actions

| Tool | Trigger | Behavior |
|---|---|---|
| list_documents | The model asks for filenames, file IDs or statuses. | Lists up to 50 records in the session repository and respects any selected files. The list can show files still processing. [list_documents_tool](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:338>) |
| search_documents | The model supplies a search phrase and optionally a document ID. It can issue multiple searches. | Calls the shared retrieval service with the authenticated organization, repository and selection scope. [search_documents_tool](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:284>) |
| check_exact_phrase | The question asks whether exact wording occurs or the answer needs to claim that exact wording is absent. | Scans normalized extracted text from every document in the selected scope, including matches crossing adjacent passage boundaries. A no-match result is conclusive only when all documents in scope have completed processing and passage indices have no gaps. Matching passages are registered for normal citations. [check_exact_phrase_tool](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:352>), [exact scan](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py:25>) |
| read_document_section | The model supplies a document ID and chunk range to expand or read. | Reads up to 10 ordered chunks per call from a completed document in scope. A request-local ledger keeps citation numbers stable across tools. [read_document_section_tool](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py:384>), [citation registry](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/evidence.py>) |
| check_evidence | The model supplies an excerpt citation and a source quote. | Confirms the quote occurs verbatim in registered evidence before it is used as a calculation input. |
| calculate / calculate_year_over_year | The model supplies quoted numbers and citations or a prior verified calculation. | Performs bounded decimal operations and returns calculation IDs plus the supporting citation numbers. |

Upload, reindex, sharing, chat export and feedback run through their own UI actions and API endpoints. [upload](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:91>) · [reindex](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:452>) · [sharing](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/shares.py:75>) · [export](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:191>) · [feedback](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:498>)

## How a scanned document becomes queryable

| Stage | Trigger and output | Scripts |
|---|---|---|
| Upload and store | The upload screen posts multipart files, a repository ID and chunk options. The API checks access, validates and hashes files, skips duplicate content in the repository, saves original bytes in local storage or S3, and commits a pending document record. It returns HTTP 202. | [UploadPage.tsx](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/UploadPage.tsx:38>), [multipart request](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/api/documents.ts:38>), [upload endpoint](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:91>), [uploads.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/uploads.py:79>), [storage.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/storage.py:241>) |
| Dispatch and claim | After commit, enqueue the document via Celery and Redis or the inline queue. The worker claims the record, marks it processing, opens the stored file and runs the configured malware scan before extraction. | [dispatch from API](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:244>), [celery_app.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/celery_app.py:6>), [worker claim](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py:101>), [open and scan](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py:155>), [malware.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/malware.py:25>) |
| Extract PDF text, OCR and visual descriptions | PyMuPDF reads native text page by page. The configured OCR provider processes pages or raster text that need OCR. In selective vision mode, PP-DocLayoutV2 detects page regions; detector confidence and region type filter candidates, while local CLIP classifies generic figure/image regions. Eligible chart and diagram crops go to the configured VLM, with a limit of 20 caption attempts per document and 8 selected visual regions per page by default. Formula crops use local PP-FormulaNet OCR when enabled. Region bounds, confidence, caption status and reported token usage are stored with the document. Legacy PDF vision and standalone image uploads remain available. | [PDF extraction](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/extractor.py:183>), [region detection and classification](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/region_detector.py:92>), [OCR routing](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/ocr.py:63>), [vision.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/vision.py:63>), [OCR and vision settings](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/config.py:104>) |
| Chunk and persist | The default upload uses layout-aware recursive splitting with a 500-token limit and up to 50 tokens of overlap within each section. The worker saves text, page number, chunk order, section and available layout metadata in PostgreSQL as it reads the file. During reindex, the prior generation is archived so existing citations can still open their source passages. | [upload defaults](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:101>), [layout extraction](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/layout.py>), [recursive chunker](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/layout_chunker.py>), [chunk writes](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py:382>), [archive migration](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/f2e8c4a6b1d0_archive_superseded_chunks.py>) |
| Embed and make searchable | Indexing embeds chunks in batches, saves vectors with their model name and marks the document completed once embedding finishes. A paused job can resume from durable progress. | [worker state and resume](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py:240>), [embedding batches](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py:452>), [ChunkEmbedding model](</Users/lakshmanmandapati/Local/Intern Master/backend/app/models.py:206>), [HNSW vector index](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/a1b2c3d4e5f6_rag_vector_index.py:13>), [GIN full text index](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/a7b9c1d3e5f8_chat_history_hybrid_search.py:26>) |

For this PDF path, the index holds **page-linked text and vectors**. It has no invoice record or line-item schema. Ask can use item rows when extraction captures them as readable text and retrieval surfaces them. Asking a question does not rerun OCR or send the original page image to the answer model. A small native text layer above the OCR threshold can skip OCR, and an OCR engine failure can return placeholder mock text. A completed status therefore describes the indexing job rather than the accuracy of every page. [PDF OCR condition](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/extractor.py:208>) · [OCR fallbacks](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/ocr.py:86>) · [data model](</Users/lakshmanmandapati/Local/Intern Master/backend/app/models.py:111>) · [RAG generation](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:338>)

## Trace of the user’s prompts

| User prompt | Behavior supported by the current code | What the transcript shows |
|---|---|---|
| “Explain about all the documents” | RAG retrieves a ranked set of passages. “All” leaves the same retrieval limit and execution path in place. | Five excerpts from one ERP manual were summarized. A source count of five does not establish five files or full document coverage. |
| “Is there Invoices attached?” | “There” is a rewrite trigger if prior context is available. Retrieval searches for relevant text. There is no document type or invoice presence check before generation. | The assistant returned the fixed fallback with five source cards and 0% confidence. Retrieved text can exist alongside an insufficient-evidence answer. |
| “Is there any Invoices?” | This wording also qualifies for the rewrite check. Each phrasing starts a fresh search and generation. There is no shared intent or evidence check to enforce the same outcome. | The assistant answered “Yes” citing Purchase Activity and Sales Activity. Those descriptions support invoice discussion. Actual invoice presence remains unconfirmed by those descriptions. |
| “Explain those” | “Those” and the short length qualify for a rewrite. The model may use the prior answer text to infer Purchase Activity and Sales Activity. The heuristic fallback only prepends the prior user question. Neither path automatically passes the previous citations into the new evidence set. | The assistant explained five excerpts, including a Bill of Material passage. The two reports it had just named were the likely referent. The actual search query and returned passages are needed to tell where the scope widened. |
| “Explain about the all the Invoices” | RAG retrieves top-ranked passages and has no exhaustive invoice enumeration step. | The assistant listed several ERP reports. |
| “In the invoices what are the line items” | The model can only use the rows surfaced in the indexed evidence. | The fallback leaves open whether item rows were absent from the original scan, lost in extraction, missed by retrieval or overlooked during generation. |

[Rewrite rules](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/query_rewrite.py:40>) · [Scope and ranking](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py:37>) · [Grounding and fallback prompt](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/llm.py:47>)

**Confidence is a retrieval and citation signal, not proof of semantic entailment.** Agent mode now verifies that citation IDs exist and checks numeric claims against cited source numbers, but the model still interprets whether a passage supports the meaning of a statement. Quick RAG confidence also should not be read as a factuality guarantee. The UI's source count is a count of cited passages; multiple passages can come from one file. [claim parser](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/confidence.py:21>) · [score calculation](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/confidence.py:62>) · [source display](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/components/research/Answer.tsx:40>)

## How to locate the failure on a replay

| Compare | What it establishes | Where to inspect |
|---|---|---|
| Original scan page and Extracted passages | A line item visible in the original but absent from stored passages points to extraction. | [original preview and passages](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/DocumentDetailPage.tsx:50>), [chunk endpoint](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py:507>) |
| “Explain those” and its actual search_query | Missing Purchase Activity and Sales Activity names make reference resolution a candidate cause. | RAG returns search_query and emits a query event. The browser shows **Last retrieval query** when the text changes. [backend event](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:338>), [frontend display](</Users/lakshmanmandapati/Local/Intern Master/frontend-react/src/pages/AskPage.tsx:393>) |
| Actual search query and returned chunks | A correctly scoped query with irrelevant chunks points to retrieval, document scope or chunking. | [retrieval ranks](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py:71>), [citation fields](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py:78>) |
| Returned passages and final answer | When passages only describe reports and the answer asserts an attached invoice, generation made an unsupported inference. | [answer prompt](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/llm.py:47>), [confidence assessment](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/confidence.py:78>) |

These examples show a product boundary that remains: chat history supplies recent text, but a new RAG turn does not automatically carry prior turn citations into the evidence set. Agent mode can make additional scoped searches and validate quoted numbers, but it cannot recover content absent from extraction or guarantee semantic entailment. A future architecture iteration could model entities and references explicitly if the product needs stable cross-turn evidence carryover or record-level existence checks.

## Python source index

The inventory covers the Python application, backend utilities, migrations, tests and practice examples present when this document was last updated. The tables below are a source index, not a guarantee that every file has been functionally exercised. See the root README for runnable checks. The original scan and deployed settings referenced by the prompt trace are not available in this repository, so that replay remains unverified.

### Application and backend utility (50)

| Script | Role |
|---|---|
| [backend/app/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/__init__.py>) | Package initializer |
| [backend/app/api/deps.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/deps.py>) | DB session, active user and rate limit dependencies |
| [backend/app/api/v1/auth.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/auth.py>) | Single account setup, login, refresh and sign-out |
| [backend/app/api/v1/chat.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/chat.py>) | Sessions, answer orchestration, streaming, export and feedback |
| [backend/app/api/v1/documents.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents.py>) | Upload, document lifecycle, previews, reindex and chunk browser |
| [backend/app/api/v1/documents_repositories.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/documents_repositories.py>) | Repository lifecycle and embedding map endpoint |
| [backend/app/api/v1/search.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/search.py>) | Direct search API with ranked passages and no answer generation |
| [backend/app/api/v1/shares.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/shares.py>) | Create, view and revoke share links |
| [backend/app/api/v1/users.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/api/v1/users.py>) | Current user endpoint |
| [backend/app/core/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/__init__.py>) | Package initializer |
| [backend/app/core/celery_app.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/celery_app.py>) | Redis broker, worker settings and recovery schedule |
| [backend/app/core/client_ip.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/client_ip.py>) | Proxy-aware client address resolution |
| [backend/app/core/config.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/config.py>) | Settings, provider defaults, URLs and limits |
| [backend/app/core/health.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/health.py>) | Readiness checks for configured dependencies |
| [backend/app/core/middleware.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/middleware.py>) | Request context, logging and response headers |
| [backend/app/core/observability.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/observability.py>) | Logging context, formatting and Sentry setup |
| [backend/app/core/rate_limit.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/rate_limit.py>) | Redis or in-memory request counters |
| [backend/app/core/security.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/security.py>) | Password hashing and JWT helpers |
| [backend/app/core/upload_limit.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/core/upload_limit.py>) | Upload request size middleware |
| [backend/app/db/base_class.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/base_class.py>) | SQLAlchemy declarative base and table naming |
| [backend/app/db/migrations/env.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/env.py>) | Alembic runtime and database connection |
| [backend/app/db/session.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/session.py>) | Async PostgreSQL engine and session factory |
| [backend/app/eval/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/eval/__init__.py>) | Package initializer |
| [backend/app/eval/__main__.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/eval/__main__.py>) | CLI entry point for evaluation |
| [backend/app/eval/harness.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/eval/harness.py>) | Offline golden-set relevance and optional faithfulness evaluation |
| [backend/app/main.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/main.py>) | FastAPI app, middleware, routers and lifespan |
| [backend/app/models.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/models.py>) | ORM models and relationships |
| [backend/app/schemas.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/schemas.py>) | Pydantic request and response models |
| [backend/app/services/agent.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/agent.py>) | Pydantic AI tool loop, steps and citations |
| [backend/app/services/evidence.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/evidence.py>) | Request-local passage registry, quote checks, calculations and answer validation |
| [backend/app/services/audit.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/audit.py>) | Write audit records |
| [backend/app/services/chunker.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/chunker.py>) | Layout-aware recursive, topic, token, sentence and Markdown chunking |
| [backend/app/services/confidence.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/confidence.py>) | Post-generation scoring of retrieval and citation signals |
| [backend/app/services/embedding.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/embedding.py>) | Embedding provider dispatch and query cache |
| [backend/app/services/embedding_map.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/embedding_map.py>) | Project chunk embeddings into three dimensions for display |
| [backend/app/services/export.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/export.py>) | Format answers, citations and transcripts for export |
| [backend/app/services/extractor.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/extractor.py>) | File and page text extraction |
| [backend/app/services/llm.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/llm.py>) | Grounded RAG prompt, model calls and streaming |
| [backend/app/services/malware.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/malware.py>) | Configured file scanning |
| [backend/app/services/ocr.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/ocr.py>) | Render scanned pages and recognize text |
| [backend/app/services/pacing.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/pacing.py>) | Provider request and token quota pacing |
| [backend/app/services/query_rewrite.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/query_rewrite.py>) | Detect follow-up wording and rewrite search text |
| [backend/app/services/reranker.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/reranker.py>) | Optional cross encoder reranking |
| [backend/app/services/retrieval.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/retrieval.py>) | Scoped hybrid retrieval and recent chat history |
| [backend/app/services/sessions.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/sessions.py>) | Token issue, rotation support and revocation records |
| [backend/app/services/sharing.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/sharing.py>) | Share token resolution and public view assembly |
| [backend/app/services/storage.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/storage.py>) | Local and S3 file persistence |
| [backend/app/services/uploads.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/uploads.py>) | Filename normalization, validation and upload spooling |
| [backend/app/services/vision.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/services/vision.py>) | Optional image caption generation |
| [backend/app/tasks/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/__init__.py>) | Celery task registration imports |
| [backend/app/tasks/ingestion.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/tasks/ingestion.py>) | Queue dispatch, extraction, embedding, retries and recovery |
| [backend/scripts/export_openapi.py](</Users/lakshmanmandapati/Local/Intern Master/backend/scripts/export_openapi.py>) | Utility that imports the FastAPI app to export its OpenAPI schema |

### Database migrations (12)

| Script | Role |
|---|---|
| [backend/app/db/migrations/env.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/env.py>) | Alembic runtime and database connection |
| [backend/app/db/migrations/versions/57f671738b02_initial_migrations.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/57f671738b02_initial_migrations.py>) | Initial migrations |
| [backend/app/db/migrations/versions/a1b2c3d4e5f6_rag_vector_index.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/a1b2c3d4e5f6_rag_vector_index.py>) | Rag vector index |
| [backend/app/db/migrations/versions/a7b9c1d3e5f8_chat_history_hybrid_search.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/a7b9c1d3e5f8_chat_history_hybrid_search.py>) | Chat history hybrid search |
| [backend/app/db/migrations/versions/aa31b84d09c7_username_password_auth.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/aa31b84d09c7_username_password_auth.py>) | Username password auth |
| [backend/app/db/migrations/versions/ab42c91e70d3_single_user.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/ab42c91e70d3_single_user.py>) | Single user |
| [backend/app/db/migrations/versions/ad64e0f213b5_rename_projects_to_documents_repositories.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/ad64e0f213b5_rename_projects_to_documents_repositories.py>) | Rename projects to documents repositories |
| [backend/app/db/migrations/versions/b8d0f2a4c6e8_document_resume_after.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/b8d0f2a4c6e8_document_resume_after.py>) | Document resume after |
| [backend/app/db/migrations/versions/c3d5e7f9a2b4_auth_sessions_invites.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/c3d5e7f9a2b4_auth_sessions_invites.py>) | Auth sessions invites |
| [backend/app/db/migrations/versions/c9e1a3b5d7f0_share_links_prompts_confidence.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/c9e1a3b5d7f0_share_links_prompts_confidence.py>) | Share links prompts confidence |
| [backend/app/db/migrations/versions/d4e6f8a0b2c5_document_storage_ingestion.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/d4e6f8a0b2c5_document_storage_ingestion.py>) | Document storage ingestion |
| [backend/app/db/migrations/versions/f2e8c4a6b1d0_archive_superseded_chunks.py](</Users/lakshmanmandapati/Local/Intern Master/backend/app/db/migrations/versions/f2e8c4a6b1d0_archive_superseded_chunks.py>) | Preserve superseded chunks for existing citation links |

### Backend tests and fixtures (36)

| Script | Role |
|---|---|
| [backend/tests/conftest.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/conftest.py>) | Shared fixtures and database availability |
| [backend/tests/sqlite_harness.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/sqlite_harness.py>) | SQLite fixture support |
| [backend/tests/test_access_control.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_access_control.py>) | Password, token and secret settings |
| [backend/tests/test_api.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_api.py>) | Core HTTP routes, setup, auth and inline ingest |
| [backend/tests/test_auth_flows.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_auth_flows.py>) | Refresh reuse and logout behavior |
| [backend/tests/test_auth_hardening.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_auth_hardening.py>) | Concurrent refresh and login handling |
| [backend/tests/test_chunker.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_chunker.py>) | Passage shape, page boundaries and overlap |
| [backend/tests/test_collab.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_collab.py>) | Confidence, Agent streaming and sharing |
| [backend/tests/test_cors_origins.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_cors_origins.py>) | Allowed frontend origin parsing |
| [backend/tests/test_database_urls.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_database_urls.py>) | PostgreSQL driver and TLS URL handling |
| [backend/tests/test_embedding.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_embedding.py>) | Embedding provider selection and vector shape |
| [backend/tests/test_embedding_cache.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_embedding_cache.py>) | Query cache and multilingual configuration |
| [backend/tests/test_embedding_gemini.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_embedding_gemini.py>) | Gemini batching, task types and pacing |
| [backend/tests/test_embedding_map.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_embedding_map.py>) | Embedding map projection |
| [backend/tests/test_extractor.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_extractor.py>) | File parsing and extraction output |
| [backend/tests/test_image_formats.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_image_formats.py>) | Image decoder allowlist |
| [backend/tests/test_ingestion_durability.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_ingestion_durability.py>) | Claims, retries, quarantine and job recovery |
| [backend/tests/test_large_documents.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_large_documents.py>) | Streaming extraction, OCR, vision, pacing and resume |
| [backend/tests/test_llm_prompt.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_llm_prompt.py>) | RAG excerpt numbering and prompt content |
| [backend/tests/test_llm_robustness.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_llm_robustness.py>) | Model fallbacks, history and robustness |
| [backend/tests/test_layout_chunker.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_layout_chunker.py>) | Layout-aware section and table chunking |
| [backend/tests/test_malware.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_malware.py>) | Scanner adapter and replies |
| [backend/tests/test_observability.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_observability.py>) | Logging context, middleware and readiness |
| [backend/tests/test_product_api.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_product_api.py>) | Repositories, documents, chat, feedback and streaming |
| [backend/tests/test_practice_database.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_practice_database.py>) | Safe standalone database practice module behavior |
| [backend/tests/test_rate_limit.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_rate_limit.py>) | Counters, fallback and endpoint limits |
| [backend/tests/test_retrieval_db.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_retrieval_db.py>) | Database search, hybrid ranking and scoping |
| [backend/tests/test_retrieval_quality.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_retrieval_quality.py>) | Rewrites, fusion, reranking and evaluation |
| [backend/tests/test_schemas.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_schemas.py>) | Pydantic contracts and ORM registry |
| [backend/tests/test_security.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_security.py>) | Passwords and access and refresh tokens |
| [backend/tests/test_storage.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_storage.py>) | Local and S3 backends and configuration |
| [backend/tests/test_upload_hardening.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_upload_hardening.py>) | Upload and preview API behavior |
| [backend/tests/test_upload_limit.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_upload_limit.py>) | Upload request size middleware |
| [backend/tests/test_uploads.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_uploads.py>) | File validation and streaming upload spooling |
| [backend/tests/test_zip_safety.py](</Users/lakshmanmandapati/Local/Intern Master/backend/tests/test_zip_safety.py>) | Archive bounds and Office container handling |

### Python practice modules (14)

| Script | Role |
|---|---|
| [python_fundamental/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/__init__.py>) | Package initializer |
| [python_fundamental/database.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/database.py>) | SQLite practice database setup and CRUD examples |
| [python_fundamental/document_information.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/document_information.py>) | Practice information extraction and profile examples |
| [python_fundamental/models.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/models.py>) | Practice document representations and examples |
| [python_fundamental/modules_practice/document_agent/__init__.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/modules_practice/document_agent/__init__.py>) | Package initializer |
| [python_fundamental/modules_practice/document_agent/__main__.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/modules_practice/document_agent/__main__.py>) | Practice command entry point |
| [python_fundamental/modules_practice/document_agent/readers.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/modules_practice/document_agent/readers.py>) | Practice document reader utilities |
| [python_fundamental/modules_practice/main.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/modules_practice/main.py>) | Practice module runner |
| [python_fundamental/oop_examples.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/oop_examples.py>) | Practice OOP readers, catalogue and importer |
| [python_fundamental/psycopg_examples.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/psycopg_examples.py>) | Practice PostgreSQL queries and transactions |
| [python_fundamental/sqlalchemy_examples.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/sqlalchemy_examples.py>) | Practice SQLAlchemy queries and transactions |
| [python_fundamental/stage3_examples.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/stage3_examples.py>) | Practice decorator example |
| [python_fundamental/tests/test_models.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/tests/test_models.py>) | Practice document representation tests |
| [python_fundamental/tests/test_oop_examples.py](</Users/lakshmanmandapati/Local/Intern Master/python_fundamental/tests/test_oop_examples.py>) | Practice OOP and decorator tests |
