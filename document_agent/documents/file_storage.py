"""Path checks and copies for application-managed document storage."""

from pathlib import Path
from pathlib import PureWindowsPath
from shutil import copyfileobj


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMPORT_DIR = PROJECT_ROOT / "incoming"
STORAGE_DIR = DATA_DIR / "documents"
CATALOGUE_PATH = DATA_DIR / "catalogue.json"


class StorageError(ValueError):
    """Raised when a path is outside its allowed directory or unsafe."""


def ensure_directory(directory: Path) -> Path:
    """Create a directory and reject a symlink at the configured location."""
    if directory.is_symlink():
        raise StorageError(f"Directory cannot be a symbolic link: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise StorageError(f"Directory cannot be a symbolic link: {directory}")
    return directory.resolve(strict=True)


def resolve_import_path(path: Path, import_dir: Path = IMPORT_DIR) -> Path:
    """Resolve an input file only when every path component stays in import_dir."""
    root = ensure_directory(import_dir)
    candidate = path if path.is_absolute() else root / path
    if ".." in candidate.parts:
        raise StorageError("Path traversal is not allowed.")

    try:
        relative_path = candidate.relative_to(root)
    except ValueError as error:
        raise StorageError("Input file must be inside the import directory.") from error

    checked_path = root
    for part in relative_path.parts:
        checked_path = checked_path / part
        if checked_path.is_symlink():
            raise StorageError("Symbolic links are not allowed for input files.")

    resolved_path = checked_path.resolve(strict=True)
    try:
        resolved_path.relative_to(root)
    except ValueError as error:
        raise StorageError("Input file resolves outside the import directory.") from error
    if not resolved_path.is_file():
        raise StorageError("Input path must refer to a regular file.")
    return resolved_path


def copy_into_storage(source: Path, filename: str, storage_dir: Path = STORAGE_DIR) -> Path:
    """Copy a validated source without overwriting an existing stored file."""
    if (
        Path(filename).name != filename
        or PureWindowsPath(filename).name != filename
        or filename in {"", ".", ".."}
        or "\x00" in filename
    ):
        raise StorageError("Stored filenames must not contain path components.")
    if storage_dir.parent != storage_dir:
        ensure_directory(storage_dir.parent)
    root = ensure_directory(storage_dir)
    destination = root / filename
    created = False
    try:
        with source.open("rb") as source_file, destination.open("xb") as target_file:
            created = True
            copyfileobj(source_file, target_file)
    except OSError:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return destination
