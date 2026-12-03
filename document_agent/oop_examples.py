"""Educational reader, composition, and inheritance examples."""

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable


@runtime_checkable
class ReaderProtocol(Protocol):
    """Structural interface for objects that can return sample content."""

    def read(self) -> str:
        """Return sample content."""
        ...


class CatalogueLike(Protocol):
    """Minimal interface required by the learning importer."""

    def add(self, content: str) -> None:
        """Store sample content."""
        ...


class DocumentReader(ABC):
    """Abstract base for readers that demonstrate format-specific behavior."""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self._encoding = "utf-8"
        self.__reader_label = type(self).__name__
        self.log_messages: list[str] = []

    @abstractmethod
    def read(self) -> str:
        """Return sample content in the reader's format."""
        raise NotImplementedError

    def describe_attribute_conventions(self) -> str:
        """Show public, conventionally internal, and mangled attributes."""
        return (
            f"public filename={self.filename}, "
            f"single-underscore encoding={self._encoding}, "
            f"double-underscore label={self.__reader_label}"
        )


class TextReader(DocumentReader):
    """Return sample text content without reading a real file."""

    def read(self) -> str:
        return f"Text sample from {self.filename}"


class CSVReader(DocumentReader):
    """Return sample CSV rows without reading a real file."""

    def read(self) -> str:
        return f"CSV sample rows from {self.filename}"


class PDFReader(DocumentReader):
    """Return sample PDF pages without reading a real file."""

    def read(self) -> str:
        return f"PDF sample pages from {self.filename}"


class EnhancedTextReader(TextReader):
    """Override read and extend its result using the parent implementation."""

    def read(self) -> str:
        return f"Enhanced text: {super().read()}"


class LoggingMixin(DocumentReader):
    """Add a read log and continue to the next read method in the MRO."""

    def read(self) -> str:
        self.log_messages.append(f"Read {self.filename}")
        return super().read()


class LoggedTextReader(LoggingMixin, TextReader):
    """Combine the logging mixin with the regular text reader."""


class AuditedTextReader(LoggingMixin, EnhancedTextReader):
    """Combine logging with the multilevel enhanced text reader."""


class DuckTypedReader:
    """A reader that provides read() without inheriting DocumentReader."""

    def __init__(self, sample_content: str) -> None:
        self.sample_content = sample_content

    def read(self) -> str:
        return self.sample_content


class LearningCatalogue:
    """A tiny in-memory stand-in used only by the importer example."""

    def __init__(self) -> None:
        self.contents: list[str] = []

    def add(self, content: str) -> None:
        self.contents.append(content)


class DocumentImporter:
    """Compose a reader and catalogue-like object to transfer sample text."""

    def __init__(self, reader: ReaderProtocol, catalogue: CatalogueLike) -> None:
        self.reader = reader
        self.catalogue = catalogue

    def import_document(self) -> str:
        """Delegate reading and pass the result to the supplied catalogue."""
        content = self.reader.read()
        self.catalogue.add(content)
        return content


def read_all(readers: list[ReaderProtocol]) -> list[str]:
    """Call read() uniformly on readers with different concrete types."""
    return [reader.read() for reader in readers]


def main() -> None:
    """Run the reader, composition, and inheritance demonstrations."""
    readers: list[ReaderProtocol] = [
        TextReader("meeting.txt"),
        CSVReader("expenses.csv"),
        PDFReader("report.pdf"),
        DuckTypedReader("Content from a duck-typed reader"),
    ]
    print("Polymorphic reads:")
    for content in read_all(readers):
        print(content)

    text_reader = TextReader("meeting.txt")
    print("\nReader attribute conventions:")
    print(text_reader.describe_attribute_conventions())

    catalogue = LearningCatalogue()
    importer = DocumentImporter(DuckTypedReader("Composed sample content"), catalogue)
    print("\nComposition via the importer:")
    print(importer.import_document())
    print(catalogue.contents)

    print("\nOverriding, super(), and multiple inheritance:")
    audited_reader = AuditedTextReader("meeting.txt")
    print(audited_reader.read())
    print(audited_reader.log_messages)
    print("AuditedTextReader MRO:")
    print(" -> ".join(cls.__name__ for cls in AuditedTextReader.mro()))

    print("\nInheritance patterns:")
    print("Single: TextReader -> DocumentReader")
    print("Multilevel: EnhancedTextReader -> TextReader -> DocumentReader")
    print("Hierarchical: TextReader, CSVReader, PDFReader -> DocumentReader")
    print("Multiple: LoggedTextReader -> LoggingMixin + TextReader")
    print(
        "Hybrid: AuditedTextReader -> LoggingMixin + "
        "EnhancedTextReader -> TextReader -> DocumentReader"
    )

    print("\nInterface approaches:")
    print("Duck typing uses the read() method that an object provides.")
    print("ABC requires explicit inheritance and concrete abstract methods.")
    print("Protocol describes the expected shape for static type checking.")


if __name__ == "__main__":
    main()
