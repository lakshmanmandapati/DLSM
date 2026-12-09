"""HTTP API application and client."""

from importlib import import_module
from typing import Any


_APPLICATION_EXPORTS = {
    "app",
    "ExtractedPageResponse",
    "ExtractedPagesResponse",
    "ProcessingStatusResponse",
}

__all__ = sorted(_APPLICATION_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _APPLICATION_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    application = import_module(".application", __name__)
    return getattr(application, name)
