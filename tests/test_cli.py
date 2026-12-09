"""Focused tests for command-line menu behavior."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from main import main
from document_agent.documents.importer import ImportOutcome


class CliTests(unittest.TestCase):
    def test_invalid_menu_selection_displays_error_and_repeats_menu(self) -> None:
        output = StringIO()
        with patch("builtins.input", side_effect=["invalid", "4"]):
            with redirect_stdout(output):
                main([])

        displayed_output = output.getvalue()
        self.assertIn(
            "Invalid choice. Please select an option from 1 to 4.",
            displayed_output,
        )
        self.assertEqual(
            displayed_output.count("1. Add Document"),
            2,
        )

    def test_import_terminal_command_reports_import_result(self) -> None:
        output = StringIO()
        outcome = ImportOutcome(
            "imported",
            "notes.txt",
            "Imported as document ID 4.",
        )
        with patch(
            "document_agent.cli.import_files", return_value=[outcome]
        ) as import_batch:
            with redirect_stdout(output):
                main(["import", "notes.txt"])

        import_batch.assert_called_once()
        self.assertIn("IMPORTED: notes.txt", output.getvalue())


if __name__ == "__main__":
    unittest.main()
