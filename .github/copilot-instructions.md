# Project Development Instructions

## Project: Document Intelligence Agent

**Goal:** Develop the existing Document Library Management System into a reliable Document Intelligence Agent that can process, extract, organize, retrieve, and answer questions from uploaded documents.

**Stack & Rules:**
- Backend: Python, FastAPI.
- Frontend: React.
- Database: PostgreSQL with SQLAlchemy ORM.
- Migrations: Alembic.
- Background processing: Existing worker architecture.
- PDF processing: Existing PDF extraction pipeline.
- OCR: Existing intelligent OCR architecture under `document_agent/ocr/`.
- LLM integration: Existing Groq integration.
- Follow existing project conventions and dependencies.
- Prefer small, maintainable changes over unnecessary architectural rewrites.

### 1. Project Architecture

**Backend:** `document_agent/`
- API routes handle HTTP requests and responses.
- Processing modules handle document extraction and classification.
- OCR modules handle image preprocessing, analysis, and recognition.
- Worker coordinates background document processing.
- Database models and schemas follow existing SQLAlchemy architecture.

**Frontend:** `frontend-react/`
- Preserve existing React architecture.
- Maintain compatibility with backend API contracts.
- Avoid unrelated UI changes.

**Tests:** `tests/`
- Follow existing testing conventions.
- Prefer focused unit tests and synthetic fixtures.

### 2. Development Rules

- Inspect the existing implementation before modifying files.
- Verify the active project root.
- Check `git status --short` before implementation.
- Preserve all existing modified, deleted, and untracked files.
- Reuse existing modules and functionality.
- Avoid duplicate implementations and unnecessary dependencies.
- Modify only files required for the requested task.
- Do not silently change unrelated functionality.
- Never claim a feature or test works without verification.

### 3. Implementation Workflow

For every feature or task:

1. Understand the objective and existing implementation.
2. Inspect relevant source files and dependencies.
3. Identify the required files and existing patterns.
4. Implement only the requested scope.
5. Add or update focused tests.
6. Run appropriate verification.
7. Review the final changes.
8. Provide an implementation report.
9. Stop and wait for user approval before starting the next stage.

Do not automatically proceed to subsequent stages.

### 4. PDF Processing Rules

**Goal:** Extract meaningful text from each PDF page using the most appropriate extraction method.

**Classification and extraction rules:**

| Page Type | Selected Method |
|---|---|
| Digital | Native text extraction |
| Scanned | Intelligent OCR |
| Mixed | Intelligent OCR |
| Ambiguous | Intelligent OCR |
| Blank | Skip |
| Unreadable | Failure |

**Strict Constraints:**
- Make extraction decisions at page level.
- Select exactly one final extraction method per page.
- Native text may be inspected for classification.
- When OCR is selected, use OCR output as the final result.
- Never merge native extraction and OCR output.
- Image presence alone must not trigger OCR.
- Do not use fixed character or word counts as mandatory extraction thresholds.
- Short but valid native text must remain eligible for native extraction.
- Blank-page detection must be conservative.
- Never discard faint scans merely because they have low visual density.
- If native extraction fails but rendering succeeds, consider OCR.
- Reuse existing PDF libraries and processing components.

### 5. OCR Rules

**Goal:** Improve OCR quality without duplicating or replacing the existing OCR architecture.

**Existing Context:**
- `document_agent/ocr/analysis.py`
- `document_agent/ocr/config.py`
- `document_agent/ocr/engine.py`
- `document_agent/ocr/models.py`
- `document_agent/ocr/preprocessing.py`
- `document_agent/ocr/recognizer.py`
- `ocr_engine.py` acts as the facade.

**Strict Constraints:**
- Reuse existing OCR components.
- Do not create a duplicate OCR engine.
- Do not duplicate preprocessing or recognition logic.
- Keep classification separate from OCR execution.
- Preserve existing feature-flag behavior.
- Treat OCR confidence as an indicator, not proof of accuracy.
- Do not claim reliable handwriting or mathematical recognition without benchmark evidence.
- Use verified ground truth when measuring WER/CER.

### 6. Database & API Safety

**Strict Constraints:**
- Do not connect to the database without explicit approval.
- Do not run migrations without explicit approval.
- Do not modify database schemas unless required by the task.
- Preserve existing API contracts unless a change is explicitly requested.
- Consider backend and frontend compatibility before changing response structures.
- Do not introduce new database statuses without understanding their impact.

### 7. Security & Environment

- Never expose API keys, credentials, passwords, or tokens.
- Do not print secret-bearing environment variables.
- Do not request credentials in chat.
- Do not modify environment configuration unnecessarily.
- Do not upgrade unrelated dependencies.
- Preserve the existing Python and dependency-management setup.

### 8. Testing & Verification

**Rules:**
- Add focused tests for new functionality.
- Cover normal cases, edge cases, and expected failures.
- Prefer mocks and synthetic fixtures where appropriate.
- Do not process real user documents for isolated unit tests.
- Run focused tests before broader test suites.
- Report actual test commands and results.
- Do not modify existing tests merely to make new tests pass.

### 9. Scope Control

**Never perform these actions without explicit approval:**
- Database connections or data modifications.
- Alembic migrations.
- Destructive Git operations.
- Commits or pushes.
- Unrelated architectural rewrites.
- Bulk document processing.
- Changes to unrelated frontend or backend functionality.

### 10. Final Implementation Report

For every completed task, report:

- **Objective:** What was requested.
- **Implementation:** What was actually completed.
- **Files Created:** New files.
- **Files Modified:** Existing files changed.
- **Design Decisions:** Important implementation choices.
- **Testing:** Commands executed and actual results.
- **Limitations:** Known issues or unresolved cases.
- **Scope Verification:** Confirmation that unrelated functionality and existing changes were preserved.
- **Next Step:** Wait for user approval.

## Most Important Rule

Understand the existing project before implementing. Follow the requested scope, preserve existing work, verify every change, report honestly, and never proceed to the next implementation stage without approval.