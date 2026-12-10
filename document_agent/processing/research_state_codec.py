"""Versioned, allow-listed JSON encoding for durable research continuations."""

from collections import deque
from dataclasses import fields, is_dataclass
from datetime import date, datetime
import importlib
from typing import Any

from pydantic import BaseModel


_MODULES = (
    "document_agent.processing.answer_generation",
    "document_agent.processing.contextual_index",
    "document_agent.processing.document_profile",
    "document_agent.processing.dynamic_extraction",
    "document_agent.processing.query_understanding",
    "document_agent.processing.research",
    "document_agent.processing.research_plan",
    "document_agent.processing.research_result",
    "document_agent.processing.research_tools",
    "document_agent.processing.retrieval",
    "document_agent.processing.structured_operations",
)
_TAG = "__research_state_type__"


def normalize_checkpoint_data(value: Any) -> Any:
    """Turn JSON arrays back into typed tuples before strict model validation."""
    if isinstance(value, list):
        return tuple(normalize_checkpoint_data(item) for item in value)
    if isinstance(value, dict):
        return {key: normalize_checkpoint_data(item) for key, item in value.items()}
    return value


def _type_name(value: type) -> str:
    return f"{value.__module__}:{value.__qualname__}"


def encode_state(value: Any) -> dict:
    """Encode only JSON values and explicitly tagged state container types."""
    if isinstance(value, BaseModel):
        return {_TAG: "model", "type": _type_name(type(value)), "value": value.model_dump(mode="json")}
    if is_dataclass(value) and not isinstance(value, type):
        return {_TAG: "dataclass", "type": _type_name(type(value)),
                "value": {item.name: encode_state(getattr(value, item.name)) for item in fields(value)}}
    if isinstance(value, datetime):
        return {_TAG: "datetime", "value": value.isoformat()}
    if isinstance(value, date):
        return {_TAG: "date", "value": value.isoformat()}
    if isinstance(value, deque):
        return {_TAG: "deque", "value": [encode_state(item) for item in value]}
    if isinstance(value, tuple):
        return {_TAG: "tuple", "value": [encode_state(item) for item in value]}
    if isinstance(value, set):
        return {_TAG: "set", "value": [encode_state(item) for item in value]}
    if isinstance(value, dict):
        return {_TAG: "dict", "value": [[encode_state(key), encode_state(item)] for key, item in value.items()]}
    if isinstance(value, list):
        return [encode_state(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported research checkpoint value: {type(value).__name__}")


def _allowed_type(name: str) -> type:
    module_name, separator, qualname = name.partition(":")
    if not separator or module_name not in _MODULES or "." in qualname:
        raise ValueError("Research checkpoint contains an unapproved type.")
    value = getattr(importlib.import_module(module_name), qualname, None)
    if not isinstance(value, type) or value.__module__ != module_name:
        raise ValueError("Research checkpoint type is unavailable.")
    if not (issubclass(value, BaseModel) or is_dataclass(value)):
        raise ValueError("Research checkpoint type is not a state model.")
    return value


def decode_state(value: Any) -> Any:
    """Decode a checkpoint using the fixed application type allow-list."""
    if isinstance(value, list):
        return [decode_state(item) for item in value]
    if not isinstance(value, dict) or _TAG not in value:
        return value
    kind = value[_TAG]
    raw = value.get("value")
    if kind == "datetime":
        return datetime.fromisoformat(raw)
    if kind == "date":
        return date.fromisoformat(raw)
    if kind == "tuple":
        return tuple(decode_state(item) for item in raw)
    if kind == "set":
        return {decode_state(item) for item in raw}
    if kind == "deque":
        return deque(decode_state(item) for item in raw)
    if kind == "dict":
        return {decode_state(key): decode_state(item) for key, item in raw}
    if kind == "model":
        model = _allowed_type(value.get("type", ""))
        if not issubclass(model, BaseModel):
            raise ValueError("Research checkpoint model type is invalid.")
        return model.model_validate(normalize_checkpoint_data(raw), strict=False)
    if kind == "dataclass":
        record = _allowed_type(value.get("type", ""))
        if not is_dataclass(record):
            raise ValueError("Research checkpoint record type is invalid.")
        decoded = {key: decode_state(item) for key, item in raw.items()}
        permitted = {item.name for item in fields(record) if item.init}
        if decoded.keys() != permitted:
            raise ValueError("Research checkpoint fields do not match this version.")
        return record(**decoded)
    raise ValueError("Research checkpoint encoding is unsupported.")
