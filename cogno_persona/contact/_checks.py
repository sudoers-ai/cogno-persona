"""What the modules of this package ask of a value before they use it."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from cogno_persona.flows._ids import is_named


def whole(value: Any, name: str, *, least: int = 1) -> int:
    """``value`` when it is a whole number, ``least`` or more. A boolean, a float (``nan`` and infinity
    with it) and a text of digits are refused: ``ValueError``, with the name and never the value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{name} must be a whole number, {least} or more")
    return value


def text_of(value: Any) -> str:
    """``value`` stripped when it is a text; ``""`` when it is not one."""
    return value.strip() if isinstance(value, str) else ""


def well_formed_items(raw: Any) -> "List[Dict[str, Any]]":
    """The well-formed items of a stored list, each one a NEW dict: changing it does not touch the row.

    An item needs a ``text`` that is not blank. It keeps ``id``, ``text``, ``at``, ``origin_sha`` (the
    digest of the text as it was first written) and, when they are there, ``persona_id`` (who learned
    it), ``origin`` and ``room`` (where it was said) and ``edited_by``/``edited_at``. Anything else is
    left out, and so is what is not a list."""
    if not isinstance(raw, (list, tuple)):
        return []
    out: "List[Dict[str, Any]]" = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        text = text_of(item.get("text"))
        if not text:
            continue
        row = {"id": str(item.get("id") or ""), "text": text, "at": item.get("at"),
               "origin_sha": str(item.get("origin_sha") or "")}
        for name in ("persona_id", "origin", "room", "edited_by"):
            if isinstance(item.get(name), str) and item[name]:
                row[name] = item[name]
        if item.get("edited_at") is not None:
            row["edited_at"] = item["edited_at"]
        out.append(row)
    return out


__all__ = ["is_named", "text_of", "well_formed_items", "whole"]
