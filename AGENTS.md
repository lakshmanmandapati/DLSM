# Repository Guidelines

## Project Structure

- `document_agent/` contains the Python backend. HTTP routes live in `api/`, catalogue and storage code in `documents/`, and database code in `db/`. Page classification, extraction, the worker, and retrieval live in `processing/`. Reusable OCR components live in `ocr/`.
- `frontend-react/src/` holds the React application and `frontend-react/public/` holds static assets. `frontend/app.py` is the Streamlit interface, and `main.py` launches the CLI.
- Use `alembic/versions/` for migrations, `tests/` for application tests, and `python_fundamental/` for exercises and their tests. Benchmark runners live in `scripts/` and fixtures and reports in `benchmarks/`.

## Build and Development

Run commands from the repository root. Follow the [setup guide](README.md#environment-setup) for PostgreSQL and Tesseract.

- `uv sync --locked` and `npm --prefix frontend-react ci` install locked dependencies.
- `uv run uvicorn document_agent.api:app --reload` starts FastAPI. Run `uv run python -m document_agent.processing.worker` separately to process uploads.
- `npm --prefix frontend-react run dev` starts Vite. `npm --prefix frontend-react run build` type-checks and bundles the frontend.

## Coding Style

Use four-space indentation and `snake_case` for Python modules and functions. Use type hints for public functions. In React, use two-space indentation, single quotes, `PascalCase` component names, and `use`-prefixed hooks. Run `npm --prefix frontend-react run lint` for Oxlint checks. Keep PDF routing page-based and preserve `INTELLIGENT_OCR_ENABLED` behavior.

## Testing

Pytest discovers `test_*.py` files, including existing `unittest` cases. Cover normal, edge, and failure cases with synthetic PDFs and mocked external services where practical. Start with `uv run pytest tests/test_page_extractor.py` for extraction changes. Run the full suite with `DOCUMENT_LIBRARY_ENV=test uv run pytest`. Database integration requires PostgreSQL 18 and `document_library_test`. For automated work, get approval before connecting to PostgreSQL or applying migrations.

## Commits and Pull Requests

Follow the history's short, imperative feature subjects, such as `feat: migrate document library UI from Streamlit to React`. In PRs, explain the behavior change, list verification commands and results, link the related issue when available, and attach screenshots for visible UI changes. Call out migration or configuration changes. Keep credentials in local `.env` and use placeholders in `.env.example`.
