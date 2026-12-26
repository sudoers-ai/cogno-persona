"""One question both modules ask of an id before it reaches a store."""

from __future__ import annotations

from typing import Any


def is_named(value: Any) -> bool:
    """Text with something in it besides spaces. An id that fails this names nobody: it is never read
    as "all of them", nor as the shared scope."""
    return isinstance(value, str) and bool(value.strip())
