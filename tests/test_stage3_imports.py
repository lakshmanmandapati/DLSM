"""Tests for real file reading, safe importing, and JSON persistence."""

from datetime import datetime
import hashlib
import json
from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from document_agent.documents.catalogue import CatalogueError, load_documents
from document_agent.documents.content_preview import read_document_preview
from document_agent.documents.file_storage import StorageError, copy_into_storage
from document_agent.documents.importer import (
    DocumentImportError,
    import_file,
    import_files,
    import_uploaded_file,
)
from document_agent.documents.readers import (
    CSVReader,
    PDFReader,
    ReaderError,
    TextReader,
)


def _write_pdf(path: Path, page_text: list[str | None]) -> None:
    writer = PdfWriter()
    for text in page_text:
        page = writer.add_blank_page(width=300, height=300)
        if text is None:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font}
                )
            }
        )
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    import_dir = tmp_path / "incoming"
    import_dir.mkdir()
    return import_dir, tmp_path / "stored", tmp_path / "catalogue.json"


@pytest.mark.parametrize(
    ("filename", "content", "file_type", "expected_text"),
    [
        ("notes.txt", b"UTF-8 text", "TXT", "UTF-8 text"),
        ("notes.md", b"# Markdown", "MD", "# Markdown"),
        ("rows.csv", b"name,total\nPen,2\n", "CSV", "name, total\nPen, 2"),
    ],
)
def test_imports_supported_text_formats(
    tmp_path: Path,
    filename: str,
    content: bytes,
    file_type: str,
    expected_text: str,
) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / filename
    source.write_bytes(content)

    outcome = import_file(
        source,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )

    assert outcome.status == "imported"
    assert outcome.document is not None
    assert outcome.document["file_type"] == file_type
    assert outcome.document["file_size"] == len(content)
    assert outcome.document["sha256"]
    assert datetime.fromisoformat(outcome.document["imported_at"]).utcoffset() is not None
    assert (storage_dir / outcome.document["storage_path"]).read_bytes() == content
    assert source.read_bytes() == content
    if file_type == "CSV":
        assert outcome.document["name"] == "rows.csv"
        assert expected_text in CSVReader(source, import_dir).read().content


def test_csv_generator_yields_rows_and_malformed_csv_fails(tmp_path: Path) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    good_csv = import_dir / "good.csv"
    good_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    assert list(CSVReader(good_csv, import_dir).iter_rows()) == [
        ["a", "b"],
        ["1", "2"],
    ]

    malformed_csv = import_dir / "bad.csv"
    malformed_csv.write_text('a,b\n"unfinished,2\n', encoding="utf-8")
    with pytest.raises(DocumentImportError, match="Could not read CSV"):
        import_file(
            malformed_csv,
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )


def test_csv_generator_closes_file_on_exhaustion_or_early_close(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import_dir, _, _ = _paths(tmp_path)
    source = import_dir / "rows.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    opened_files = []
    original_open = Path.open

    def tracked_open(path: Path, *args, **kwargs):
        opened_file = original_open(path, *args, **kwargs)
        opened_files.append(opened_file)
        return opened_file

    monkeypatch.setattr(Path, "open", tracked_open)
    reader = CSVReader(source, import_dir)

    rows = reader.iter_rows()
    assert next(rows) == ["a", "b"]
    rows.close()
    assert opened_files[-1].closed

    assert list(reader.iter_rows()) == [["a", "b"], ["1", "2"]]
    assert opened_files[-1].closed


def test_text_reader_uses_else_and_finally_and_chains_read_errors(
    tmp_path: Path,
) -> None:
    import_dir, _, _ = _paths(tmp_path)
    readable = import_dir / "readable.txt"
    readable.write_text("text", encoding="utf-8")
    reader = TextReader(readable, import_dir)

    assert reader.read().content == "text"
    assert reader.last_read_finished

    unreadable = import_dir / "unreadable.txt"
    unreadable.write_bytes(b"\xff")
    failed_reader = TextReader(unreadable, import_dir)
    with pytest.raises(ReaderError) as error:
        failed_reader.read()

    assert isinstance(error.value.__cause__, UnicodeDecodeError)
    assert failed_reader.last_read_finished


def test_pdf_import_preserves_text_from_nonblank_pages(tmp_path: Path) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / "mixed.pdf"
    _write_pdf(source, ["First page text", None, "Third page text"])

    outcome = import_file(
        source,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )

    assert outcome.status == "imported"
    assert outcome.document["page_count"] == 3
    assert outcome.document["sha256"]
    assert outcome.document["storage_path"]
    assert "First page text" in PDFReader(source, import_dir).read().content
    assert "Third page text" in PDFReader(source, import_dir).read().content


def test_pdf_without_selectable_text_is_imported_for_background_ocr(
    tmp_path: Path,
) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / "scan.pdf"
    _write_pdf(source, [None, None])

    outcome = import_file(
        source,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )

    assert outcome.status == "imported"
    assert outcome.document is not None
    assert outcome.document["page_count"] == 2
    assert storage_dir.is_dir()
    assert (storage_dir / outcome.document["storage_path"]).is_file()
    assert len(load_documents(catalogue_path)) == 4


def test_duplicate_content_is_skipped_and_same_name_different_content_is_kept(
    tmp_path: Path,
) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    first_dir = import_dir / "first"
    second_dir = import_dir / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "report.txt"
    duplicate = second_dir / "copy.txt"
    different = second_dir / "report.txt"
    first.write_text("same bytes", encoding="utf-8")
    duplicate.write_text("same bytes", encoding="utf-8")
    different.write_text("different bytes", encoding="utf-8")

    imported = import_file(
        first,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )
    skipped = import_file(
        duplicate,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )
    retained = import_file(
        different,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )

    assert imported.status == "imported"
    assert skipped.status == "skipped"
    assert retained.status == "imported"
    assert len(load_documents(catalogue_path)) == 5
    assert len(list(storage_dir.iterdir())) == 2


def test_missing_files_unsupported_images_and_reader_failures(tmp_path: Path) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)

    with pytest.raises(DocumentImportError, match="Could not import"):
        import_file(
            import_dir / "missing.txt",
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )

    image = import_dir / "photo.png"
    image.write_bytes(b"not imported")
    outcomes = import_files(
        [image],
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )
    assert outcomes[0].status == "failed"
    assert "Image files are not supported" in outcomes[0].message

    broken = import_dir / "broken.txt"
    broken.write_bytes(b"\xff")
    with pytest.raises(DocumentImportError, match="Could not read text") as error:
        import_file(
            broken,
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )
    assert error.value.__cause__ is not None

    malformed_pdf = import_dir / "malformed.pdf"
    malformed_pdf.write_bytes(b"not a PDF")
    with pytest.raises(DocumentImportError, match="Could not read PDF"):
        import_file(
            malformed_pdf,
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )


def test_storage_rejects_traversal_in_destination_name(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    source.write_text("safe", encoding="utf-8")

    with pytest.raises(StorageError, match="path components"):
        copy_into_storage(source, "../outside.txt", tmp_path / "stored")

    assert not (tmp_path / "outside.txt").exists()


def test_batch_import_continues_after_one_file_fails(tmp_path: Path) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    bad_csv = import_dir / "bad.csv"
    good_text = import_dir / "good.txt"
    bad_csv.write_text('"unterminated', encoding="utf-8")
    good_text.write_text("valid", encoding="utf-8")

    outcomes = import_files(
        [bad_csv, good_text],
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )

    assert [outcome.status for outcome in outcomes] == ["failed", "imported"]
    assert any(document["name"] == "good.txt" for document in load_documents(catalogue_path))


def test_traversal_and_symbolic_link_inputs_are_rejected(tmp_path: Path) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = import_dir / "linked.txt"
    link.symlink_to(outside)

    for source in (Path("../outside.txt"), link):
        with pytest.raises(DocumentImportError):
            import_file(
                source,
                import_dir=import_dir,
                storage_dir=storage_dir,
                catalogue_path=catalogue_path,
            )

    linked_storage = tmp_path / "storage-link"
    linked_storage.symlink_to(tmp_path / "outside-storage", target_is_directory=True)
    safe_source = import_dir / "safe.txt"
    safe_source.write_text("safe", encoding="utf-8")
    with pytest.raises((DocumentImportError, StorageError)):
        import_file(
            safe_source,
            import_dir=import_dir,
            storage_dir=linked_storage,
            catalogue_path=catalogue_path,
        )


def test_catalogue_survives_reload_and_corrupted_json_is_reported(
    tmp_path: Path,
) -> None:
    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / "persistent.md"
    source.write_text("# Keep me", encoding="utf-8")

    outcome = import_file(
        source,
        import_dir=import_dir,
        storage_dir=storage_dir,
        catalogue_path=catalogue_path,
    )
    reloaded = load_documents(catalogue_path)

    assert outcome.document is not None
    found = next(row for row in reloaded if row["id"] == outcome.document["id"])
    assert found["name"] == "persistent.md"
    assert found["storage_path"] == outcome.document["storage_path"]

    catalogue_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(CatalogueError, match="Could not load catalogue"):
        load_documents(catalogue_path)


def test_temporary_upload_is_cleaned_up_after_reader_failure(
    tmp_path: Path,
) -> None:
    import_dir = tmp_path / "incoming"

    with pytest.raises(DocumentImportError, match="Image files are not supported"):
        import_uploaded_file(
            "photo.png",
            b"not an image reader input",
            import_dir=import_dir,
            storage_dir=tmp_path / "stored",
            catalogue_path=tmp_path / "catalogue.json",
        )

    assert import_dir.is_dir()
    assert list(import_dir.iterdir()) == []


def test_preview_is_bounded_and_reports_unavailable_content(tmp_path: Path) -> None:
    storage_dir = tmp_path / "stored"
    storage_dir.mkdir()
    stored = storage_dir / "preview.txt"
    stored.write_text("0123456789", encoding="utf-8")

    preview = read_document_preview(
        {"storage_path": stored.name},
        storage_dir=storage_dir,
        max_chars=5,
    )
    missing = read_document_preview({"storage_path": "missing.txt"}, storage_dir=storage_dir)
    empty_reference = read_document_preview({"storage_path": ""}, storage_dir=storage_dir)

    assert preview.content == "01234"
    assert preview.truncated
    assert missing.content is None
    assert missing.message == "The managed file is missing or unreadable."
    assert empty_reference.content is None
    assert empty_reference.message == "No managed file is available for preview."


def test_preview_reports_empty_unsupported_and_ocr_files(tmp_path: Path) -> None:
    storage_dir = tmp_path / "stored"
    storage_dir.mkdir()
    empty = storage_dir / "empty.txt"
    empty.write_text("", encoding="utf-8")
    image = storage_dir / "image.png"
    image.write_bytes(b"not previewable")
    scan = storage_dir / "scan.pdf"
    _write_pdf(scan, [None])

    empty_preview = read_document_preview(
        {"storage_path": empty.name},
        storage_dir=storage_dir,
    )
    image_preview = read_document_preview(
        {"storage_path": image.name},
        storage_dir=storage_dir,
    )
    pdf_preview = read_document_preview(
        {"storage_path": scan.name},
        storage_dir=storage_dir,
    )

    assert empty_preview.content is None
    assert empty_preview.message == "The managed file contains no previewable text."
    assert image_preview.content is None
    assert image_preview.message == "This file type cannot be previewed."
    assert pdf_preview.content is None
    assert "OCR may be required" in pdf_preview.message


def test_preview_rejects_traversal_and_symbolic_links(tmp_path: Path) -> None:
    storage_dir = tmp_path / "stored"
    storage_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside content", encoding="utf-8")
    link = storage_dir / "linked.txt"
    link.symlink_to(outside)

    traversal = read_document_preview(
        {"storage_path": "../outside.txt"},
        storage_dir=storage_dir,
    )
    symbolic_link = read_document_preview(
        {"storage_path": link.name},
        storage_dir=storage_dir,
    )

    assert traversal.content is None
    assert symbolic_link.content is None
    assert "outside content" not in str(traversal)
    assert "outside content" not in str(symbolic_link)


def test_failed_catalogue_write_removes_new_unreferenced_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.documents.importer as importer

    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / "failed-write.txt"
    source.write_text("copy then fail", encoding="utf-8")

    def fail_write(*args, **kwargs):
        raise CatalogueError("injected catalogue failure")

    monkeypatch.setattr(importer, "add_imported_record", fail_write)
    with pytest.raises(CatalogueError, match="injected catalogue failure"):
        import_file(
            source,
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )

    assert storage_dir.is_dir()
    assert list(storage_dir.iterdir()) == []


def test_failed_catalogue_write_preserves_a_referenced_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import document_agent.documents.importer as importer

    import_dir, storage_dir, catalogue_path = _paths(tmp_path)
    source = import_dir / "referenced.txt"
    content = b"copy then fail but referenced"
    source.write_bytes(content)
    stored_name = f"{hashlib.sha256(content).hexdigest()}.txt"
    catalogue_path.write_text(
        json.dumps(
            [
                {
                    "id": 41,
                    "name": "older metadata",
                    "file_type": "TXT",
                    "file_size": 0,
                    "sha256": "b" * 64,
                    "imported_at": "2026-01-02T03:04:05+00:00",
                    "status": "available",
                    "page_count": None,
                    "storage_path": stored_name,
                }
            ]
        ),
        encoding="utf-8",
    )

    def fail_write(*args, **kwargs):
        raise CatalogueError("injected catalogue failure")

    monkeypatch.setattr(importer, "add_imported_record", fail_write)
    with pytest.raises(CatalogueError, match="injected catalogue failure"):
        import_file(
            source,
            import_dir=import_dir,
            storage_dir=storage_dir,
            catalogue_path=catalogue_path,
        )

    assert (storage_dir / stored_name).read_bytes() == content
