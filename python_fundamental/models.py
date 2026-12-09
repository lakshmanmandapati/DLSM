"""Examples of representing document metadata with classes and dataclasses."""

from dataclasses import dataclass, field
from typing import TypedDict


SUPPORTED_FILE_TYPES = ("TXT", "PDF", "CSV", "MD")
ALLOWED_DOCUMENT_STATUSES = ("available", "archived", "processing")


class SavedDocumentRecord(TypedDict):
    """Dictionary shape accepted by the alternative constructor."""

    id: int
    name: str
    file_type: str


def is_supported_file_type(file_type: str) -> bool:
    """Check a file type using a regular module-level function."""
    return file_type.strip().upper() in SUPPORTED_FILE_TYPES


class DocumentClass:
    """A document metadata record represented by a regular Python class."""

    library_name = "Document Library"

    def __init__(
        self,
        document_id: int,
        name: str,
        file_type: str,
        status: str = "available",
    ) -> None:
        """Initialize this object; ``self`` refers to the current instance."""
        self.document_id = document_id
        self.name = name
        self.file_type = file_type
        self.status = status

    @property
    def status(self) -> str:
        """Return the document's current status."""
        return self._status

    @status.setter
    def status(self, value: str) -> None:
        if value not in ALLOWED_DOCUMENT_STATUSES:
            allowed = ", ".join(ALLOWED_DOCUMENT_STATUSES)
            raise ValueError(f"Status must be one of: {allowed}.")
        self._status = value

    def display_info(self) -> None:
        """Print this object's document attributes."""
        print(f"ID: {self.document_id}")
        print(f"Name: {self.name}")
        print(f"File type: {self.file_type}")
        print(f"Status: {self.status}")

    @classmethod
    def from_saved_record(cls, record: SavedDocumentRecord) -> "DocumentClass":
        """Create an object from a saved-record dictionary."""
        return cls(record["id"], record["name"], record["file_type"])

    @staticmethod
    def is_supported_file_type(file_type: str) -> bool:
        """Check a file type without using instance or class state."""
        return file_type.strip().upper() in SUPPORTED_FILE_TYPES

    def __str__(self) -> str:
        """Return a readable document description."""
        return (
            f"{self.name} (ID: {self.document_id}, "
            f"type: {self.file_type}, status: {self.status})"
        )

    def __repr__(self) -> str:
        """Return a developer-friendly representation."""
        return (
            f"DocumentClass(document_id={self.document_id!r}, "
            f"name={self.name!r}, file_type={self.file_type!r}, "
            f"status={self.status!r})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DocumentClass):
            return False
        return (
            self.document_id,
            self.name,
            self.file_type,
            self.status,
        ) == (
            other.document_id,
            other.name,
            other.file_type,
            other.status,
        )


@dataclass
class Document:
    """A document metadata record represented by a dataclass."""

    id: int
    name: str
    file_type: str


class MutableDefaultTagsDocument:
    """Intentionally demonstrate that a mutable default is shared."""

    def __init__(self, name: str, tags: list[str] = []) -> None:
        self.name = name
        self.tags = tags


class IndependentTagsDocument:
    """Give each regular-class object its own tags list by default."""

    def __init__(self, name: str, tags: list[str] | None = None) -> None:
        self.name = name
        self.tags = [] if tags is None else tags


@dataclass
class TaggedDocument:
    """A dataclass whose tags list is created separately for each object."""

    name: str
    tags: list[str] = field(default_factory=list)


def _display_attributes(document: DocumentClass | Document) -> None:
    """Print a document's metadata attributes."""
    document_id = (
        document.document_id
        if isinstance(document, DocumentClass)
        else document.id
    )
    print(f"ID: {document_id}")
    print(f"Name: {document.name}")
    print(f"File type: {document.file_type}")


def main() -> None:
    """Display dictionary, class, and dataclass document examples."""
    dictionary_document: SavedDocumentRecord = {
        "id": 1,
        "name": "Meeting Notes",
        "file_type": "TXT",
    }
    print("Dictionary representation:")
    print(dictionary_document)

    print("\nCreating a regular class object from the dictionary:")
    saved_document = DocumentClass.from_saved_record(dictionary_document)
    saved_document.display_info()

    print("\nStatic method file-type check:")
    print(
        "TXT is supported:",
        DocumentClass.is_supported_file_type("TXT"),
    )
    print("DOCX is supported:", DocumentClass.is_supported_file_type("DOCX"))
    print(
        "The module-level comparison is called by name:",
        is_supported_file_type("TXT"),
    )

    class_documents = [
        DocumentClass(2, "Expense Report", "CSV"),
        DocumentClass(3, "Project Brief", "PDF"),
    ]
    print("\nRegular class objects:")
    for document in class_documents:
        document.display_info()
        print(f"Library name: {document.library_name}")
        print()

    print("Controlled status property:")
    class_documents[0].status = "processing"
    print(class_documents[0].status)
    try:
        class_documents[0].status = "unknown"
    except ValueError as error:
        print(f"Invalid status was rejected: {error}")
    print(f"Status is still {class_documents[0].status}")

    print("Changing an instance attribute:")
    class_documents[0].name = "Updated Expense Report"
    for document in class_documents:
        _display_attributes(document)
        print()

    print("Changing the class attribute:")
    DocumentClass.library_name = "Updated Document Library"
    for document in class_documents:
        print(f"{document.name}: {document.library_name}")

    print("\nAssigning the same attribute name to one instance:")
    class_documents[0].library_name = "Personal Library"
    print(f"{class_documents[0].name}: {class_documents[0].library_name}")
    print(f"{class_documents[1].name}: {class_documents[1].library_name}")
    print(f"Class value: {DocumentClass.library_name}")

    print("\nString representation, equality, identity, and hashing:")
    first_value = DocumentClass(10, "Meeting Notes", "TXT")
    equal_value = DocumentClass(10, "Meeting Notes", "TXT")
    different_value = DocumentClass(11, "Expense Report", "CSV")
    print(str(first_value))
    print(repr(first_value))
    print("Equal values:", first_value == equal_value)
    print("Same object:", first_value is equal_value)
    print("Different values are equal:", first_value == different_value)
    try:
        hash(first_value)
    except TypeError:
        print("Mutable value objects with custom equality are unhashable.")
    print("Python hash() is for collections, not a SHA-256 content digest.")

    print("\nShared mutable default list problem:")
    shared_tag_documents = [
        MutableDefaultTagsDocument("First tagged document"),
        MutableDefaultTagsDocument("Second tagged document"),
    ]
    shared_tag_documents[0].tags.append("shared tag")
    for document in shared_tag_documents:
        print(f"{document.name}: {document.tags}")

    print("\nIndependent lists with a None default:")
    independent_tag_documents = [
        IndependentTagsDocument("First tagged document"),
        IndependentTagsDocument("Second tagged document"),
    ]
    independent_tag_documents[0].tags.append("first document tag")
    for document in independent_tag_documents:
        print(f"{document.name}: {document.tags}")

    dataclass_documents = [
        Document(4, "Research Notes", "MD"),
        Document(5, "Meeting Summary", "TXT"),
    ]
    print("\nDataclass objects:")
    for document in dataclass_documents:
        _display_attributes(document)
        print(document)
        print()

    print("Independent lists with dataclass default_factory:")
    tagged_dataclass_documents = [
        TaggedDocument("First tagged dataclass"),
        TaggedDocument("Second tagged dataclass"),
    ]
    tagged_dataclass_documents[0].tags.append("first dataclass tag")
    for document in tagged_dataclass_documents:
        print(f"{document.name}: {document.tags}")


if __name__ == "__main__":
    main()
