"""Two questions the modules of this package ask of a value before they use it."""

from __future__ import annotations

from typing import Any

from cogno_persona.flows._ids import is_named


def whole(value: Any, name: str, *, least: int = 1) -> int:
    """``value`` when it is a whole number, ``least`` or more. A boolean, a float (``nan`` and infinity
    with it) and a text of digits are refused: ``ValueError``, with the name and never the value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} must be a whole number, {least} or more")
    return value


__all__ = ["is_named", "whole"]
