"""Focused tests for document catalogue behavior."""

import unittest

from document_agent.documents.catalogue import (
    DocumentRecord,
    add_document,
    get_document_by_id,
    list_documents,
)


class CatalogueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.documents: list[DocumentRecord] = [
            {"id": 2, "name": "Existing report", "file_type": "PDF"}
        ]

    def test_add_document_to_empty_catalogue_starts_with_id_one(self) -> None:
        documents: list[DocumentRecord] = []

        document, error = add_document("First document", "TXT", documents)

        self.assertIsNone(error)
        self.assertEqual(
            document,
            {"id": 1, "name": "First document", "file_type": "TXT"},
        )
        self.assertEqual(documents, [document])

    def test_add_document_normalizes_fields_and_uses_next_unique_id(self) -> None:
        document, error = add_document("  Meeting notes  ", " txt ", self.documents)

        self.assertIsNone(error)
        self.assertEqual(
            document,
            {"id": 3, "name": "Meeting notes", "file_type": "TXT"},
        )
        self.assertEqual([item["id"] for item in self.documents], [2, 3])

    def test_add_document_rejects_empty_name_and_unsupported_type(self) -> None:
        empty_name, empty_name_error = add_document("  ", "TXT", self.documents)
        invalid_type, invalid_type_error = add_document(
            "Notes", "DOCX", self.documents
        )

        self.assertIsNone(empty_name)
        self.assertIn("cannot be empty", empty_name_error)
        self.assertIsNone(invalid_type)
        self.assertIn("File type must be one of", invalid_type_error)
        self.assertEqual(
            self.documents,
            [{"id": 2, "name": "Existing report", "file_type": "PDF"}],
        )

    def test_list_and_lookup_return_records_without_exposing_catalogue(self) -> None:
        listed = list_documents(self.documents)
        listed[0]["name"] = "Changed copy"

        self.assertEqual(
            get_document_by_id(2, self.documents)["name"],
            "Existing report",
        )
        self.assertIsNone(get_document_by_id(99, self.documents))

    def test_inspection_of_unknown_document_id_returns_none(self) -> None:
        self.assertIsNone(get_document_by_id(999, self.documents))


if __name__ == "__main__":
    unittest.main()
