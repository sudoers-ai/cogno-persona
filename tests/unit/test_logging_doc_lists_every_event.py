"""LOGGING.md lists the events this package writes, and no other.

An operator who filters by an event reads its name on that page. One that the code writes and the page
does not list is a line nobody looks for; one that only the page has is a filter that never matches.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import cogno_persona

PKG = Path(cogno_persona.__file__).parent
PAGE = Path(__file__).resolve().parents[2] / "LOGGING.md"


def _written(source: str) -> "set[str]":
    """The event names inside the text constants of a module, docstrings left out."""
    tree = ast.parse(source)
    prose = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    texts = [n.value for n in ast.walk(tree)
             if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in prose]
    return {name for text in texts for name in re.findall(r"\bevent=([a-z_]+)", text)}


def _listed(page: str) -> "set[str]":
    """The names of the page; ``event=one|two`` lists two."""
    groups = re.findall(r"`event=([a-z_|]+)`", page)
    return {name for group in groups for name in group.split("|")}


def test_the_page_and_the_package_have_the_same_events():
    written = {name for path in PKG.rglob("*.py") for name in _written(path.read_text(encoding="utf-8"))}
    assert _listed(PAGE.read_text(encoding="utf-8")) == written


def test_the_two_readers_read():
    """Control: two readers that found nothing would agree about it."""
    source = '"""prose event=in_prose"""\nlog.warning("event=in_a_line error=%s", error)'
    assert _written(source) == {"in_a_line"}
    assert _listed("- WARNING `event=one|two` and `event=three` (`error`)") == {"one", "two", "three"}
