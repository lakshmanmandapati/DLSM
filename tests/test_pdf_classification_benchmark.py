import json
from pathlib import Path

import scripts.pdf_classification_benchmark as benchmark


def _record(expected: str, actual: str) -> dict[str, str]:
    return {
        "expected_classification": expected,
        "actual_classification": actual,
    }


def test_classification_metrics_include_confusion_and_per_class_scores() -> None:
    records = [
        _record("NATIVE", "NATIVE"),
        _record("OCR", "NATIVE"),
        _record("OCR", "OCR"),
        _record("SKIP", "OCR"),
        _record("SKIP", "SKIP"),
        _record("FAILURE", "FAILURE"),
    ]

    metrics = benchmark.calculate_metrics(records)

    assert metrics["overall_accuracy"] == 4 / 6
    assert metrics["confusion_matrix"]["OCR"] == {
        "NATIVE": 1,
        "OCR": 1,
        "SKIP": 0,
        "FAILURE": 0,
    }
    assert metrics["per_class"]["NATIVE"] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": 2 / 3,
        "support": 1,
    }
    assert metrics["per_class"]["OCR"] == {
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "support": 2,
    }
    assert metrics["per_class"]["SKIP"]["recall"] == 0.5
    assert metrics["per_class"]["FAILURE"]["f1"] == 1.0


def test_false_native_unnecessary_ocr_and_blank_metrics_use_expected_denominators() -> None:
    records = [
        _record("OCR", "NATIVE"),
        _record("OCR", "OCR"),
        _record("NATIVE", "OCR"),
        _record("SKIP", "OCR"),
        _record("SKIP", "SKIP"),
        _record("FAILURE", "FAILURE"),
    ]

    metrics = benchmark.calculate_metrics(records)

    assert metrics["false_native_rate"] == 0.5
    assert metrics["unnecessary_ocr_rate"] == 1.0
    assert metrics["blank_skip_recall"] == 0.5
    assert metrics["content_preservation_rate"] == 1.0
    assert metrics["blank_page_accuracy"] == 5 / 6
    assert metrics["ocr_usage_rate"] == 3 / 6


def test_empty_metrics_report_undefined_rates_as_none() -> None:
    metrics = benchmark.calculate_metrics([])

    assert metrics["evaluated_pages"] == 0
    assert metrics["overall_accuracy"] is None
    assert metrics["false_native_rate"] is None
    assert metrics["unnecessary_ocr_rate"] is None
    assert metrics["blank_skip_recall"] is None
    assert metrics["ocr_usage_rate"] is None
    assert all(
        values["precision"] is None
        and values["recall"] is None
        and values["f1"] is None
        for values in metrics["per_class"].values()
    )


def test_unverified_and_missing_references_are_excluded(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(
        json.dumps(
            {
                "dataset_id": "exclusion-test",
                "pages": [
                    {
                        "document_id": "unverified",
                        "page_number": 1,
                        "source_type": "real_pdf",
                        "source_pdf": (
                            "benchmarks/pdf_classification/pdfs/not-read.pdf"
                        ),
                        "expected_classification": "OCR",
                        "reference_verification_status": "unverified",
                    },
                    {
                        "document_id": "unverified-synthetic",
                        "page_number": 1,
                        "source_type": "synthetic",
                        "fixture_id": "native_digital",
                        "expected_classification": "NATIVE",
                        "reference_verification_status": "unverified",
                    },
                    {
                        "document_id": "missing-label",
                        "page_number": 1,
                        "source_type": "synthetic",
                        "fixture_id": "not-generated",
                        "reference_verification_status": (
                            benchmark.SYNTHETIC_VERIFICATION_STATUS
                        ),
                    },
                    {
                        "document_id": "missing-pdf",
                        "page_number": 1,
                        "source_type": "real_pdf",
                        "source_pdf": (
                            "benchmarks/pdf_classification/pdfs/missing.pdf"
                        ),
                        "expected_classification": "NATIVE",
                        "reference_verification_status": (
                            benchmark.REAL_VERIFICATION_STATUS
                        ),
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    result = benchmark.run_benchmark(
        dataset_path,
        tmp_path / "results",
        allow_real_pdfs=True,
    )

    assert result["records"] == []
    assert result["metrics"]["overall_accuracy"] is None
    assert {
        row["document_id"]: row["exclusion_reason"]
        for row in result["excluded_records"]
    } == {
        "unverified": "unverified_reference",
        "unverified-synthetic": "unverified_synthetic_fixture_label",
        "missing-label": "missing_or_invalid_expected_classification",
        "missing-pdf": "missing_source_pdf",
    }


def test_synthetic_dataset_runs_multipage_records_and_writes_repeatable_outputs(
    tmp_path: Path,
) -> None:
    first = benchmark.run_benchmark(
        output_dir=tmp_path / "first",
    )
    second = benchmark.run_benchmark(
        output_dir=tmp_path / "second",
    )

    first_json = (tmp_path / "first" / "classification_results.json").read_bytes()
    second_json = (tmp_path / "second" / "classification_results.json").read_bytes()
    first_report = (tmp_path / "first" / "classification_report.md").read_bytes()
    second_report = (tmp_path / "second" / "classification_report.md").read_bytes()

    assert first_json == second_json
    assert first_report == second_report
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert first["synthetic_pages"] == 13
    assert first["real_pdf_pages"] == 0
    assert len(first["records"]) == 13
    assert all(
        row["reference_verification_status"]
        == benchmark.SYNTHETIC_VERIFICATION_STATUS
        for row in first["records"]
    )
    multi_page_rows = [
        row for row in first["records"] if row["document_id"] == "mixed-multipage"
    ]
    assert [row["page_number"] for row in multi_page_rows] == [1, 2, 3]
    assert [row["actual_classification"] for row in multi_page_rows] == [
        "NATIVE",
        "OCR",
        "SKIP",
    ]
    assert "Confusion matrix" in first_report.decode("utf-8")
