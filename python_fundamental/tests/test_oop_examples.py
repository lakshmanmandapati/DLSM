"""Pytest coverage for the Stage 2 object-oriented learning examples."""

import pytest

from python_fundamental.models import (
    ALLOWED_DOCUMENT_STATUSES,
    DocumentClass,
)
from python_fundamental.oop_examples import (
    AuditedTextReader,
    CSVReader,
    DocumentImporter,
    DocumentReader,
    DuckTypedReader,
    EnhancedTextReader,
    LearningCatalogue,
    LoggedTextReader,
    LoggingMixin,
    PDFReader,
    ReaderProtocol,
    TextReader,
    read_all,
)
from python_fundamental.stage3_examples import sample_operation


@pytest.mark.parametrize("status", ALLOWED_DOCUMENT_STATUSES)
def test_status_property_accepts_allowed_values(status: str) -> None:
    document = DocumentClass(1, "Notes", "TXT")

    document.status = status

    assert document.status == status


def test_status_property_rejects_invalid_values_without_changing_status() -> None:
    document = DocumentClass(1, "Notes", "TXT")

    with pytest.raises(ValueError, match="Status must be one of"):
        document.status = "missing"

    assert document.status == "available"


def test_string_and_repr_represent_document_for_people_and_developers() -> None:
    document = DocumentClass(7, "Meeting Notes", "TXT")

    assert str(document) == (
        "Meeting Notes (ID: 7, type: TXT, status: available)"
    )
    assert repr(document) == (
        "DocumentClass(document_id=7, name='Meeting Notes', "
        "file_type='TXT', status='available')"
    )


def test_equality_compares_values_while_is_compares_identity() -> None:
    original = DocumentClass(7, "Meeting Notes", "TXT")
    equal_copy = DocumentClass(7, "Meeting Notes", "TXT")
    different = DocumentClass(8, "Expense Report", "CSV")

    assert original == equal_copy
    assert original is not equal_copy
    assert original != different


def test_mutable_equal_documents_are_not_hashable() -> None:
    document = DocumentClass(7, "Meeting Notes", "TXT")

    assert DocumentClass.__hash__ is None
    with pytest.raises(TypeError):
        hash(document)


def test_reader_implementations_work_through_a_common_interface() -> None:
    readers = [
        TextReader("meeting.txt"),
        CSVReader("expenses.csv"),
        PDFReader("report.pdf"),
    ]

    assert read_all(readers) == [
        "Text sample from meeting.txt",
        "CSV sample rows from expenses.csv",
        "PDF sample pages from report.pdf",
    ]
    assert all(isinstance(reader, DocumentReader) for reader in readers)


def test_reader_attribute_conventions_and_controlled_status() -> None:
    reader = TextReader("meeting.txt")
    description = reader.describe_attribute_conventions()

    assert reader.filename == "meeting.txt"
    assert reader._encoding == "utf-8"
    assert "_DocumentReader__reader_label" in vars(reader)
    assert not hasattr(reader, "__reader_label")
    assert "public filename=meeting.txt" in description
    assert "single-underscore encoding=utf-8" in description

    document = DocumentClass(1, "Notes", "TXT")
    with pytest.raises(ValueError):
        document.status = "invalid"
    assert document.status == "available"


def test_composition_importer_delegates_to_reader_and_catalogue() -> None:
    reader = DuckTypedReader("sample content")
    catalogue = LearningCatalogue()
    importer = DocumentImporter(reader, catalogue)

    result = importer.import_document()

    assert result == "sample content"
    assert catalogue.contents == ["sample content"]


def test_duck_typed_reader_satisfies_protocol_without_abc_inheritance() -> None:
    reader = DuckTypedReader("duck-typed content")

    assert isinstance(reader, ReaderProtocol)
    assert not isinstance(reader, DocumentReader)
    assert read_all([reader]) == ["duck-typed content"]


def test_abstract_reader_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError, match="abstract"):
        DocumentReader("document.txt")


def test_single_multilevel_and_hierarchical_inheritance() -> None:
    assert TextReader.__bases__ == (DocumentReader,)
    assert issubclass(TextReader, DocumentReader)

    assert EnhancedTextReader.__bases__ == (TextReader,)
    assert issubclass(EnhancedTextReader, DocumentReader)

    assert issubclass(CSVReader, DocumentReader)
    assert issubclass(PDFReader, DocumentReader)


def test_multiple_and_hybrid_inheritance_patterns() -> None:
    assert LoggedTextReader.__bases__ == (LoggingMixin, TextReader)
    assert issubclass(LoggedTextReader, LoggingMixin)
    assert issubclass(LoggedTextReader, TextReader)

    assert AuditedTextReader.__bases__ == (LoggingMixin, EnhancedTextReader)
    assert issubclass(AuditedTextReader, LoggingMixin)
    assert issubclass(AuditedTextReader, EnhancedTextReader)
    assert issubclass(AuditedTextReader, DocumentReader)


def test_method_override_super_mixin_and_mro() -> None:
    enhanced_reader = EnhancedTextReader("meeting.txt")
    assert enhanced_reader.read() == "Enhanced text: Text sample from meeting.txt"

    audited_reader = AuditedTextReader("meeting.txt")
    assert audited_reader.read() == (
        "Enhanced text: Text sample from meeting.txt"
    )
    assert audited_reader.log_messages == ["Read meeting.txt"]

    mro = AuditedTextReader.mro()
    expected_order = [
        AuditedTextReader,
        LoggingMixin,
        EnhancedTextReader,
        TextReader,
        DocumentReader,
    ]
    assert [class_type for class_type in mro if class_type in expected_order] == (
        expected_order
    )
    assert isinstance(audited_reader, TextReader)
    assert isinstance(audited_reader, DocumentReader)
    assert issubclass(AuditedTextReader, TextReader)


def test_timing_decorator_preserves_function_metadata() -> None:
    assert sample_operation.__name__ == "sample_operation"
    assert sample_operation() == "timed sample"
