"""Normalize scalar HDF5 schema attributes when identifying pipeline artifacts."""

from __future__ import annotations

from operator import index
from typing import Any


def schema_name(raw: Any) -> str | None:
    """Decode fixed- or variable-length UTF-8 and strip trailing NULs."""
    if isinstance(raw, (bytes, bytearray)):   # numpy.bytes_ is a bytes subclass
        try:
            return bytes(raw).rstrip(b"\x00").decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(raw, str):
        return raw.rstrip("\x00")
    return None


def has_schema(attrs: Any, expected: str, version: int | None = None) -> bool:
    """True when `attrs["schema"]` names `expected` (in any accepted form) and, if given, `schema_version` matches."""
    if schema_name(attrs.get("schema")) != expected:
        return False
    if version is None:
        return True
    try:
        return index(attrs.get("schema_version")) == version
    except TypeError:
        return False
