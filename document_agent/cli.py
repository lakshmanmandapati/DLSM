"""Command-line menu and commands for the document library."""

import argparse
from pathlib import Path
import sys

from document_agent.documents.catalogue import (
    CatalogueError,
    get_document_by_id,
    list_documents,
)
from document_agent.documents.content_preview import read_document_preview
from document_agent.documents.file_storage import IMPORT_DIR, STORAGE_DIR
from document_agent.documents.importer import ImportOutcome, import_files


def _show_documents() -> None:
    """Print all persisted documents."""
    try:
        documents = list_documents()
    except CatalogueError as error:
        print(f"Could not load catalogue: {error}")
        return
    if not documents:
        print("The document library is empty.")
        return

    print("\nDocument Library")
    print("-" * 72)
    for document in documents:
        print(
            f"ID: {document['id']} | Name: {document['name']} "
            f"| Type: {document['file_type']} | Size: {document['file_size']} bytes "
            f"| Status: {document['status']}"
        )


def _show_import_outcomes(outcomes: list[ImportOutcome]) -> None:
    for outcome in outcomes:
        print(f"{outcome.status.upper()}: {outcome.name} - {outcome.message}")


def _add_document() -> None:
    """Prompt for files located inside the configured incoming directory."""
    raw_paths = input(
        f"File name(s) inside {IMPORT_DIR} (comma-separated): "
    )
    paths = [Path(name.strip()) for name in raw_paths.split(",") if name.strip()]
    if not paths:
        print("Enter at least one file name.")
        return
    _show_import_outcomes(import_files(paths))


def _inspect_document(document_id: int) -> None:
    """Print complete metadata for an existing document."""
    try:
        document = get_document_by_id(document_id)
    except CatalogueError as error:
        print(f"Could not load catalogue: {error}")
        return
    if document is None:
        print(f"No document found with ID {document_id}.")
        return

    print("\nDocument Details")
    for key, value in document.items():
        print(f"{key.replace('_', ' ').title()}: {value}")
    preview = read_document_preview(document, storage_dir=STORAGE_DIR)
    print("\nContent Preview")
    if preview.content is not None:
        print(preview.content)
        if preview.truncated:
            print("[Preview truncated]")
    else:
        print(preview.message)


def _run_menu() -> None:
    while True:
        print(
            "\nDocument Library Management System\n"
            "1. Add Document\n"
            "2. List Documents\n"
            "3. Inspect Document by ID\n"
            "4. Exit"
        )
        choice = input("Enter your choice: ").strip()
        if choice == "1":
            _add_document()
        elif choice == "2":
            _show_documents()
        elif choice == "3":
            raw_document_id = input("Document ID: ").strip()
            try:
                _inspect_document(int(raw_document_id))
            except ValueError:
                print("Please enter a valid numeric document ID.")
        elif choice == "4":
            print("Thank you for using the Document Library Management System.")
            break
        else:
            print("Invalid choice. Please select an option from 1 to 4.")


def _run_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Document library commands")
    commands = parser.add_subparsers(dest="command", required=True)
    import_command = commands.add_parser("import", help="Import files from incoming/")
    import_command.add_argument("paths", nargs="+", help="File names inside incoming/")
    commands.add_parser("list", help="List catalogue documents")
    inspect_command = commands.add_parser("inspect", help="Inspect a document ID")
    inspect_command.add_argument("document_id", type=int)
    args = parser.parse_args(argv)

    if args.command == "import":
        _show_import_outcomes(import_files([Path(path) for path in args.paths]))
    elif args.command == "list":
        _show_documents()
    else:
        _inspect_document(args.document_id)


def main(argv: list[str] | None = None) -> None:
    """Run the menu when no arguments are supplied, otherwise run a command."""
    arguments = sys.argv[1:] if argv is None else argv
    if arguments:
        _run_command(arguments)
    else:
        _run_menu()


if __name__ == "__main__":
    main()
