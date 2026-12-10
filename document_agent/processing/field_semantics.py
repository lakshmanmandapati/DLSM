"""Small, conservative normalization helpers for document field labels."""

import re

from document_agent.processing.contextual_index import normalize_index_value


def normalize_field_label(value: str) -> str:
    """Normalize common label variants without guessing unrelated fields."""
    normalized = normalize_index_value(value).replace("_", " ")
    tokens = re.findall(r"[a-z0-9]+|#", normalized)
    if tokens and tokens[-1] in {"no", "#"}:
        tokens[-1] = "number"
    elif tokens and tokens[-1] == "numbers":
        tokens[-1] = "number"
    elif tokens and tokens[-1] == "nos":
        tokens[-1] = "number"
    elif tokens and tokens[-1] == "ids":
        tokens[-1] = "id"
    if tokens and tokens[0] == "inv":
        tokens[0] = "invoice"
    if tokens and tokens[0] == "ack":
        tokens[0] = "acknowledgment"
    return " ".join(tokens)
