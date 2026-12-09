from contextlib import nullcontext
from datetime import timedelta
import logging
from pathlib import Path
from threading import Event

import pytest

import document_agent.processing.worker as worker
from document_agent.processing.page_extractor import PageExtractionResult


def _claim() -> worker.ClaimedJob:
    return worker.ClaimedJob(
        job_id=1,
        version_id=2,
        document_id=3,
        owner_id=4,
        storage_path="sample.pdf",
        claim_token="test-claim",
        attempt_count=1,
    )


def _stub_worker_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "configured_max_attempts", lambda: 3)

    def resolve_managed_file(claim: worker.ClaimedJob, root: Path) -> Path:
        return root / str(claim.storage_path)

    def lease_heartbeat(
        claim: worker.ClaimedJob,
        lease_duration: timedelta,
    ):
        assert claim.job_id == 1
        assert lease_duration.total_seconds() > 0
        return nullcontext(Event())

    def complete_job(
        claim: worker.ClaimedJob,
        pages: list[PageExtractionResult],
    ) -> bool:
        assert claim.job_id == 1
        assert pages
        return True

    monkeypatch.setattr(
        worker,
        "_resolve_managed_file",
        resolve_managed_file,
    )
    monkeypatch.setattr(worker, "_lease_heartbeat", lease_heartbeat)
    monkeypatch.setattr(worker, "complete_job", complete_job)


def test_intelligent_ocr_flag_defaults_to_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, raising=False)

    assert not worker.configured_intelligent_ocr_enabled()


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("FALSE", False)])
def test_intelligent_ocr_flag_reads_boolean_values(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    expected: bool,
) -> None:
    monkeypatch.setenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, value)

    assert worker.configured_intelligent_ocr_enabled() is expected


def test_intelligent_ocr_flag_rejects_ambiguous_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, "enabled")

    with pytest.raises(ValueError, match="must be 'true' or 'false'"):
        worker.configured_intelligent_ocr_enabled()


def test_worker_uses_legacy_extractor_call_when_flag_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_worker_dependencies(monkeypatch)
    monkeypatch.delenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, raising=False)
    caplog.set_level(logging.INFO)
    calls: list[tuple[Path, dict[str, object]]] = []

    def extractor(path: Path, **kwargs: object) -> list[PageExtractionResult]:
        calls.append((path, kwargs))
        return [PageExtractionResult(1, "private extracted content", "extracted")]

    assert worker.process_claimed_job(
        _claim(),
        storage_dir=tmp_path,
        extractor=extractor,
    )

    assert calls == [(tmp_path / "sample.pdf", {"import_dir": tmp_path})]
    assert "OCR mode=legacy" in caplog.text
    assert "private extracted content" not in caplog.text


def test_worker_passes_intelligent_ocr_flag_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_worker_dependencies(monkeypatch)
    monkeypatch.setenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, "true")
    caplog.set_level(logging.INFO)
    calls: list[tuple[Path, dict[str, object]]] = []

    def extractor(path: Path, **kwargs: object) -> list[PageExtractionResult]:
        calls.append((path, kwargs))
        return [
            PageExtractionResult(1, "recognized text", "ocr_extracted"),
            PageExtractionResult(2, None, "unreadable", "OCR failed."),
        ]

    assert worker.process_claimed_job(
        _claim(),
        storage_dir=tmp_path,
        extractor=extractor,
    )

    assert calls == [
        (
            tmp_path / "sample.pdf",
            {"import_dir": tmp_path, "intelligent_ocr_enabled": True},
        )
    ]
    assert "pages=2 unreadable=1 OCR mode=intelligent" in caplog.text
    assert "recognized text" not in caplog.text


def test_worker_records_extraction_failures_without_logging_contents(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_worker_dependencies(monkeypatch)
    monkeypatch.delenv(worker.INTELLIGENT_OCR_ENABLED_ENVIRONMENT_VARIABLE, raising=False)
    handled: list[type[Exception]] = []

    def handle_failure(claim: worker.ClaimedJob, error: Exception) -> bool:
        assert claim.job_id == 1
        handled.append(type(error))
        return True

    monkeypatch.setattr(worker, "handle_processing_failure", handle_failure)

    def unexpected_completion(
        claim: worker.ClaimedJob,
        pages: list[PageExtractionResult],
    ) -> bool:
        pytest.fail(
            f"Failed extraction for job {claim.job_id} must not be completed: {pages!r}"
        )

    monkeypatch.setattr(worker, "complete_job", unexpected_completion)

    def failing_extractor(path: Path, **kwargs: object) -> list[PageExtractionResult]:
        assert path == tmp_path / "sample.pdf"
        assert kwargs == {"import_dir": tmp_path}
        raise RuntimeError("sensitive document text")

    assert not worker.process_claimed_job(
        _claim(),
        storage_dir=tmp_path,
        extractor=failing_extractor,
    )

    assert handled == [RuntimeError]
    assert "RuntimeError" in caplog.text
    assert "sensitive document text" not in caplog.text


def test_extraction_api_response_contract_remains_stable() -> None:
    from document_agent.api import (
        ExtractedPageResponse,
        ExtractedPagesResponse,
        ProcessingStatusResponse,
    )

    page = ExtractedPageResponse(
        page_number=1,
        extracted_text="Extracted page text",
        status="ocr_extracted",
        error_summary=None,
    )
    pages = ExtractedPagesResponse(
        document_id=5,
        version_number=1,
        total=1,
        offset=0,
        limit=50,
        pages=[page],
    )
    status = ProcessingStatusResponse(
        document_id=5,
        version_number=1,
        status="completed",
        attempt_count=1,
        created_at=None,
        started_at=None,
        completed_at=None,
        error_summary=None,
    )

    assert set(pages.model_dump()) == {
        "document_id",
        "version_number",
        "total",
        "offset",
        "limit",
        "pages",
    }
    assert set(page.model_dump()) == {
        "page_number",
        "extracted_text",
        "status",
        "error_summary",
    }
    assert status.model_dump()["status"] == "completed"
