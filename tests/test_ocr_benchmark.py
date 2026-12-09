import json
import sys

from PIL import Image
import pytest

import scripts.ocr_benchmark as benchmark
from scripts.ocr_benchmark import (
    ModelConfig,
    add_accuracy_metrics,
    build_experiment_configurations,
    calculate_error_metrics,
    edit_error_counts,
    normalize_for_scoring,
    preprocess_image,
    rank_configurations,
    read_ground_truth,
    run_one_configuration,
    select_best_preprocessing,
    summarize_accuracy,
)


def test_normalization_preserves_punctuation_and_numbers() -> None:
    assert normalize_for_scoring("Ｆoo,\n 2024!") == "foo, 2024!"


def test_error_metrics_count_word_and_character_edits() -> None:
    metrics = calculate_error_metrics("red blue", "red glue green")

    assert metrics["word_errors"] == {
        "distance": 2,
        "substitutions": 1,
        "deletions": 0,
        "insertions": 1,
    }
    assert metrics["reference_word_count"] == 2
    assert metrics["wer"] == 1
    assert metrics["character_errors"]["distance"] > 0
    assert metrics["cer"] == (
        metrics["character_errors"]["distance"]
        / metrics["reference_character_count"]
    )
    assert edit_error_counts(["one", "two"], ["one"]) == {
        "distance": 1,
        "substitutions": 0,
        "deletions": 1,
        "insertions": 0,
    }
    empty_hypothesis = calculate_error_metrics("red blue", "")
    assert empty_hypothesis["wer"] == 1
    assert empty_hypothesis["cer"] == 1


def test_experiment_configurations_keep_default_arguments_omitted() -> None:
    preprocessing = build_experiment_configurations()

    assert [config.experiment for config in preprocessing] == list("ABCDE")
    assert (preprocessing[0].oem, preprocessing[0].psm) == (None, None)
    assert [
        (config.experiment, config.preprocessing, config.oem, config.psm)
        for config in preprocessing[1:]
    ] == [
        ("B", "grayscale", 1, 3),
        ("C", "threshold", 1, 3),
        ("D", "denoise_threshold", 1, 3),
        ("E", "threshold_deskew", 1, 3),
    ]

    full_matrix = build_experiment_configurations("threshold_deskew")
    assert [
        (config.experiment, config.preprocessing, config.oem, config.psm)
        for config in full_matrix[5:]
    ] == [
        ("F", "threshold_deskew", 1, 4),
        ("G", "threshold_deskew", 1, 6),
        ("H", "threshold_deskew", 1, 11),
    ]


def test_preprocessing_selection_requires_matching_verified_coverage() -> None:
    rows = []
    for experiment, word_errors in zip("BCDE", [2, 0, 1, 3]):
        rows.append(
            {
                "experiment": experiment,
                "source_pdf": "data/source.pdf",
                "page": 4,
                "status": "ok",
                "accuracy_status": "verified",
                "wer": word_errors / 10,
                "cer": word_errors / 50,
                "reference_word_count": 10,
                "reference_character_count": 50,
                "word_errors": {"distance": word_errors},
                "character_errors": {"distance": word_errors},
                "elapsed_seconds": 0.5,
            }
        )

    assert select_best_preprocessing(rows) == "threshold"

    rows[-1]["accuracy_status"] = "unverified"
    assert select_best_preprocessing(rows) is None


def test_preprocessing_keeps_original_image_unchanged() -> None:
    original = Image.new("RGB", (4, 4), (120, 120, 120))
    original_before = original.tobytes()

    processed, angle = preprocess_image(original, "original")

    assert processed is not original
    assert processed.tobytes() == original_before
    assert original.tobytes() == original_before
    assert angle is None
    processed.close()
    original.close()


def test_new_preprocessing_combinations_return_processed_images() -> None:
    original = Image.new("RGB", (40, 20), "white")
    for method in ("denoise_threshold", "threshold_deskew"):
        processed, _ = preprocess_image(original, method)
        assert processed.mode == "L"
        assert processed.size == original.size
        processed.close()
    original.close()


def test_each_experiment_uses_its_generated_tesseract_options(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        benchmark,
        "render_page",
        lambda document, page_number, dpi: Image.new(
            "RGB",
            (24 + page_number + dpi // 144 + int(document is None), 16),
            "white",
        ),
    )
    ocr_calls = []

    def fake_ocr(image, *, lang, config, timeout):
        assert image.mode in {"L", "RGB"}
        ocr_calls.append((lang, config, timeout))
        return "sample"

    monkeypatch.setattr(benchmark.pytesseract, "image_to_string", fake_ocr)
    output_dir = tmp_path / "run" / "outputs"
    output_dir.mkdir(parents=True)
    pdf_path = tmp_path / "source.pdf"
    models = {
        "installed-default": ModelConfig("installed-default", None, None),
        "installed-eng-oem1": ModelConfig("installed-eng-oem1", None, 1),
    }

    configurations = build_experiment_configurations("grayscale")
    rows = [
        run_one_configuration(
            document=object(),
            pdf_path=pdf_path,
            page_number=1,
            model=models[configuration.model],
            dpi=configuration.dpi,
            psm=configuration.psm,
            preprocessing=configuration.preprocessing,
            output_dir=output_dir,
            experiment=configuration.experiment,
        )
        for configuration in configurations
    ]

    assert all(row["status"] == "ok" for row in rows)
    assert len(ocr_calls) == len(configurations) == 8
    assert all(language == "eng" for language, _, _ in ocr_calls)
    assert ocr_calls[0][1] == ""
    assert ocr_calls[1][1] == "--oem 1 --psm 3"
    assert ocr_calls[5][1] == "--oem 1 --psm 4"
    assert ocr_calls[6][1] == "--oem 1 --psm 6"
    assert ocr_calls[7][1] == "--oem 1 --psm 11"
    assert all(row["dpi"] == 144 and row["ocr_seconds"] >= 0 for row in rows)


@pytest.mark.parametrize(
    ("reference_status", "expected_not_run"),
    [("unverified", 3), ("verified", 0)],
)
def test_matrix_runs_psm_sweep_only_after_verified_preprocessing(
    tmp_path,
    monkeypatch,
    reference_status,
    expected_not_run,
) -> None:
    work_root = tmp_path / "benchmark"
    ground_truth = work_root / "ground_truth"
    ground_truth.mkdir(parents=True)
    pdf_path = tmp_path / "data" / "source.pdf"
    pdf_path.parent.mkdir()
    pdf_path.write_bytes(b"mock PDF")
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "source_pdf": "data/source.pdf",
                "pages": {
                    "1": {
                        "file": "page-001.txt",
                        "status": reference_status,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    if reference_status == "verified":
        (ground_truth / "page-001.txt").write_text("text", encoding="utf-8")

    class FakePdfDocument:
        def __init__(self, path):
            self.path = path

        def __len__(self):
            return 1

        def close(self):
            pass

    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "WORK_ROOT", work_root)
    monkeypatch.setattr(benchmark.pdfium, "PdfDocument", FakePdfDocument)
    monkeypatch.setattr(
        benchmark,
        "render_page",
        lambda document, page_number, dpi: Image.new(
            "RGB",
            (24 + page_number + dpi // 144 + int(document is None), 16),
            "white",
        ),
    )
    monkeypatch.setattr(
        benchmark,
        "installed_tesseract_info",
        lambda: {
            "version": "tesseract test",
            "tessdata_dir": None,
            "languages": ["eng"],
            "eng_traineddata": None,
        },
    )
    monkeypatch.setattr(
        benchmark,
        "check_model_compatibility",
        lambda model: (
            model.name in {"installed-default", "installed-eng-oem1"},
            None,
        ),
    )
    ocr_calls = []
    monkeypatch.setattr(
        benchmark.pytesseract,
        "image_to_string",
        lambda image, **kwargs: (
            ocr_calls.append(kwargs["config"]) or ("text" if image.width else "")
        ),
    )
    monkeypatch.setattr(benchmark, "package_version", lambda name: name)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ocr_benchmark.py",
            "--pdf",
            str(pdf_path),
            "--pages",
            "1",
            "--ground-truth-dir",
            str(ground_truth),
            "--experiment-matrix",
        ],
    )

    assert benchmark.main() == 0

    run_dir = next((work_root / "results").iterdir())
    rows = benchmark._read_rows(run_dir / "runs.jsonl")
    assert len(rows) == 8
    assert sum(row["status"] == "ok" for row in rows) == 8 - expected_not_run
    assert sum(row["status"] == "not_run" for row in rows) == expected_not_run
    assert len(ocr_calls) == 8 - expected_not_run
    assert [row["experiment"] for row in rows[-3:]] == ["F", "G", "H"]
    if reference_status == "verified":
        assert all(row["wer"] == row["cer"] == 0 for row in rows)
        assert rows[-1]["preprocessing"] in benchmark.EXPERIMENT_PREPROCESSING.values()
    else:
        assert all("wer" not in row and "cer" not in row for row in rows)
        assert "not selected" in rows[-1]["preprocessing"]


def test_unverified_reference_is_not_scored_or_ranked(tmp_path) -> None:
    ground_truth = tmp_path / "ground_truth"
    ground_truth.mkdir()
    (ground_truth / "page-004.txt").write_text(
        "Replace with a manually verified transcription.",
        encoding="utf-8",
    )
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "source_pdf": "data/source.pdf",
                "pages": {
                    "4": {
                        "file": "page-004.txt",
                        "status": "unverified",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert read_ground_truth(ground_truth, 4) == ("unverified", None)
    rows = [
        {
            "page": 4,
            "model": "tessdata_fast",
            "oem": 1,
            "psm": 3,
            "dpi": 144,
            "preprocessing": "original",
            "status": "ok",
            "accuracy_status": "unverified",
            "elapsed_seconds": 0.5,
        }
    ]
    accuracy = summarize_accuracy(rows)
    rankings = rank_configurations(accuracy)

    assert accuracy["configurations"][0]["wer_micro"] is None
    assert rankings["best_accuracy"] is None
    assert rankings["best_accuracy_speed_tradeoff"] is None
    assert rankings["fastest"]["model"] == "tessdata_fast"


def test_verified_reference_is_scored_against_the_matching_page(tmp_path) -> None:
    ground_truth = tmp_path / "ground_truth"
    ground_truth.mkdir()
    (ground_truth / "page-004.txt").write_text("red blue", encoding="utf-8")
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "source_pdf": "data/source.pdf",
                "pages": {
                    "4": {
                        "file": "page-004.txt",
                        "status": "verified",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    output_dir = run_dir / "outputs"
    output_dir.mkdir(parents=True)
    (output_dir / "page-004.txt").write_text("red glue", encoding="utf-8")
    row = {
        "page": 4,
        "source_pdf": "data/source.pdf",
        "model": "tessdata_fast",
        "oem": 1,
        "psm": 3,
        "dpi": 144,
        "preprocessing": "original",
        "status": "ok",
        "elapsed_seconds": 0.5,
        "output_file": "outputs/page-004.txt",
    }

    add_accuracy_metrics(row, run_dir, ground_truth)

    assert row["accuracy_status"] == "verified"
    assert row["word_errors"] == {
        "distance": 1,
        "substitutions": 1,
        "deletions": 0,
        "insertions": 0,
    }
    assert row["wer"] == 0.5


def test_ground_truth_source_pdf_must_match_before_scoring(tmp_path) -> None:
    ground_truth = tmp_path / "ground_truth"
    ground_truth.mkdir()
    (ground_truth / "page-004.txt").write_text("red blue", encoding="utf-8")
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "source_pdf": "data/another.pdf",
                "pages": {
                    "4": {
                        "file": "page-004.txt",
                        "status": "verified",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    assert read_ground_truth(
        ground_truth,
        4,
        "data/source.pdf",
    ) == ("source_pdf_mismatch", None)


def test_missing_unreadable_and_empty_ocr_outputs_are_not_silent(
    tmp_path,
) -> None:
    ground_truth = tmp_path / "ground_truth"
    ground_truth.mkdir()
    (ground_truth / "page-004.txt").write_text("red blue", encoding="utf-8")
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "source_pdf": "data/source.pdf",
                "pages": {
                    "4": {
                        "file": "page-004.txt",
                        "status": "verified",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    output_dir = run_dir / "outputs"
    output_dir.mkdir(parents=True)
    output_path = output_dir / "page-004.txt"
    base_row = {
        "page": 4,
        "source_pdf": "data/source.pdf",
        "status": "ok",
        "output_file": "outputs/page-004.txt",
    }

    output_path.write_text("", encoding="utf-8")
    empty_row = dict(base_row)
    add_accuracy_metrics(empty_row, run_dir, ground_truth)
    assert empty_row["ocr_output_status"] == "empty"
    assert empty_row["wer"] == empty_row["cer"] == 1

    output_path.unlink()
    missing_row = dict(base_row)
    add_accuracy_metrics(missing_row, run_dir, ground_truth)
    assert missing_row["accuracy_status"] == "missing_ocr_output"

    output_path.write_bytes(b"\xff")
    unreadable_row = dict(base_row)
    add_accuracy_metrics(unreadable_row, run_dir, ground_truth)
    assert unreadable_row["accuracy_status"] == "invalid_ocr_output"
    assert unreadable_row["ocr_output_status"] == "unreadable"


def test_reference_path_cannot_escape_ground_truth_directory(tmp_path) -> None:
    ground_truth = tmp_path / "ground_truth"
    ground_truth.mkdir()
    (tmp_path / "outside.txt").write_text("should not be read", encoding="utf-8")
    (ground_truth / "manifest.json").write_text(
        json.dumps(
            {
                "pages": {
                    "4": {
                        "file": "../outside.txt",
                        "status": "verified",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert read_ground_truth(ground_truth, 4) == (
        "invalid_reference_path",
        None,
    )
