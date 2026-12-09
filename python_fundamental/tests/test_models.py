"""Tests for the Stage 2 document representation examples."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

from python_fundamental.models import (
    Document,
    DocumentClass,
    IndependentTagsDocument,
    MutableDefaultTagsDocument,
    SavedDocumentRecord,
    TaggedDocument,
    is_supported_file_type,
)


class DocumentRepresentationTests(unittest.TestCase):
    def test_regular_class_stores_document_attributes(self) -> None:
        document = DocumentClass(7, "Meeting Notes", "TXT")

        self.assertEqual(document.document_id, 7)
        self.assertEqual(document.name, "Meeting Notes")
        self.assertEqual(document.file_type, "TXT")

    def test_instance_method_displays_document_attributes(self) -> None:
        document = DocumentClass(7, "Meeting Notes", "TXT")
        output = StringIO()

        with redirect_stdout(output):
            document.display_info()

        self.assertEqual(
            output.getvalue(),
            "ID: 7\nName: Meeting Notes\nFile type: TXT\nStatus: available\n",
        )

    def test_class_method_creates_document_from_saved_record(self) -> None:
        record: SavedDocumentRecord = {
            "id": 8,
            "name": "Expense Report",
            "file_type": "CSV",
        }

        document = DocumentClass.from_saved_record(record)

        self.assertIsInstance(document, DocumentClass)
        self.assertEqual(document.document_id, 8)
        self.assertEqual(document.name, "Expense Report")
        self.assertEqual(document.file_type, "CSV")

    def test_static_method_checks_supported_and_unsupported_types(self) -> None:
        self.assertTrue(DocumentClass.is_supported_file_type("pdf"))
        self.assertFalse(DocumentClass.is_supported_file_type("DOCX"))

    def test_module_function_checks_file_type_independently(self) -> None:
        self.assertTrue(is_supported_file_type(" txt "))
        self.assertFalse(is_supported_file_type("DOCX"))

    def test_instance_attribute_changes_do_not_affect_other_objects(self) -> None:
        first_document = DocumentClass(7, "Meeting Notes", "TXT")
        second_document = DocumentClass(8, "Expense Report", "CSV")

        first_document.name = "Updated Notes"

        self.assertEqual(first_document.name, "Updated Notes")
        self.assertEqual(second_document.name, "Expense Report")

    def test_class_attribute_is_shared_and_can_be_shadowed_by_an_instance(self) -> None:
        first_document = DocumentClass(7, "Meeting Notes", "TXT")
        second_document = DocumentClass(8, "Expense Report", "CSV")
        original_library_name = DocumentClass.library_name
        self.addCleanup(
            setattr,
            DocumentClass,
            "library_name",
            original_library_name,
        )

        DocumentClass.library_name = "Updated Library"
        self.assertEqual(first_document.library_name, "Updated Library")
        self.assertEqual(second_document.library_name, "Updated Library")

        first_document.library_name = "Personal Library"

        self.assertEqual(first_document.library_name, "Personal Library")
        self.assertEqual(second_document.library_name, "Updated Library")
        self.assertEqual(DocumentClass.library_name, "Updated Library")

    def test_dataclass_stores_document_attributes(self) -> None:
        document = Document(8, "Expense Report", "CSV")

        self.assertEqual(document.id, 8)
        self.assertEqual(document.name, "Expense Report")
        self.assertEqual(document.file_type, "CSV")

    def test_dataclass_has_generated_representation(self) -> None:
        document = Document(9, "Project Brief", "PDF")

        self.assertEqual(
            repr(document),
            "Document(id=9, name='Project Brief', file_type='PDF')",
        )

    def test_mutable_default_list_is_shared_between_objects(self) -> None:
        first_document = MutableDefaultTagsDocument("First document")
        second_document = MutableDefaultTagsDocument("Second document")
        first_document.tags.clear()
        self.addCleanup(first_document.tags.clear)

        first_document.tags.append("shared tag")

        self.assertIs(first_document.tags, second_document.tags)
        self.assertEqual(second_document.tags, ["shared tag"])

    def test_none_default_creates_independent_regular_class_lists(self) -> None:
        first_document = IndependentTagsDocument("First document")
        second_document = IndependentTagsDocument("Second document")

        first_document.tags.append("first tag")

        self.assertIsNot(first_document.tags, second_document.tags)
        self.assertEqual(second_document.tags, [])

    def test_dataclass_default_factory_creates_independent_lists(self) -> None:
        first_document = TaggedDocument("First document")
        second_document = TaggedDocument("Second document")

        first_document.tags.append("first tag")

        self.assertIsNot(first_document.tags, second_document.tags)
        self.assertEqual(second_document.tags, [])

    def test_explicitly_supplied_tags_are_retained(self) -> None:
        regular_tags = ["meeting"]
        dataclass_tags = ["report"]
        regular_document = IndependentTagsDocument("Meeting notes", regular_tags)
        dataclass_document = TaggedDocument("Project report", dataclass_tags)

        self.assertIs(regular_document.tags, regular_tags)
        self.assertEqual(regular_document.tags, ["meeting"])
        self.assertIs(dataclass_document.tags, dataclass_tags)
        self.assertEqual(dataclass_document.tags, ["report"])


if __name__ == "__main__":
    unittest.main()
