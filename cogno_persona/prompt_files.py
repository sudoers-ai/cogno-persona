"""
cogno_persona.prompt_files — an editable store of prompt FILES, grouped by category.

The backing of a prompt editor: an operator lists the prompts of a deployment by **category**
(one directory each), reads one, saves it, or deletes the edited copy to go back to the default
the deployment ships. A Protocol port and two adapters:

* ``InMemoryPromptStore`` — dev/tests, seedable;
* ``FilePromptStore`` — ``<root>/<category>/<filename>`` on disk, path-traversal safe.

**The mechanism is here; the CATEGORIES are the host's.** Which groups of prompts a deployment
lets somebody edit is a product answer, so the table arrives as a parameter and nothing in this
module names one. Who may reach an editor is the host's question too: this store authorizes
nobody.

Not to be confused with :mod:`cogno_persona.loader`, which READS a persona's slots with their
versions, nor with :mod:`cogno_persona.prompt_templates`, which remembers the templates a
deployment has already run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Protocol, runtime_checkable


@runtime_checkable
class PromptStore(Protocol):
    """Prompt files grouped by category. Async — a real adapter does file/DB I/O."""

    async def list_prompts(self) -> dict: ...                     # {category: [{filename, content}]}
    async def get(self, category: str, filename: str) -> Optional[str]: ...
    async def put(self, category: str, filename: str, content: str) -> None: ...
    async def delete(self, category: str, filename: str) -> None: ...   # back to the default


class InMemoryPromptStore:
    """Process-local prompts — dev/tests. ``categories`` are listed even while empty; a seed or a
    ``put`` under any other category is kept and listed too."""

    def __init__(self, seed: Optional[dict] = None, *, categories: Iterable[str] = ()) -> None:
        # {category: {filename: content}}
        self._p: dict[str, dict[str, str]] = {c: {} for c in categories}
        for cat, files in (seed or {}).items():
            self._p.setdefault(cat, {}).update(files)

    async def list_prompts(self) -> dict:
        return {cat: [{"filename": f, "content": c} for f, c in sorted(files.items())]
                for cat, files in self._p.items()}

    async def get(self, category: str, filename: str) -> Optional[str]:
        return self._p.get(category, {}).get(filename)

    async def put(self, category: str, filename: str, content: str) -> None:
        self._p.setdefault(category, {})[filename] = content

    async def delete(self, category: str, filename: str) -> None:
        self._p.get(category, {}).pop(filename, None)   # absent → nothing to restore, no error


class FilePromptStore:
    """Reads/writes ``<root>/<category>/<filename>``. Path-traversal safe: a category or a
    filename that resolves outside ``root``, through a link too, is a ``ValueError`` on every
    operation that names one, and is absent from the listing. A link to a file INSIDE the root is that
    file.

    ``categories`` has no default: they are the directories :meth:`list_prompts` looks in, and a
    store that silently listed nothing would read as a deployment with no prompts. A category
    whose directory does not exist is listed empty; only ``*.txt`` files are listed.
    """

    def __init__(self, root: "str | Path", categories: Iterable[str]) -> None:
        self._root = Path(root).resolve()
        self._categories = tuple(categories)

    def _safe(self, category: str, filename: str) -> Path:
        p = (self._root / category / filename).resolve()
        if self._root not in p.parents:
            raise ValueError("path escapes prompt root")
        return p

    async def list_prompts(self) -> dict:
        out: dict = {}
        for cat in self._categories:
            d = self._root / cat
            out[cat] = []
            for f in sorted(d.glob("*.txt")) if d.is_dir() else []:
                try:
                    p = self._safe(cat, f.name)                # the check of the single read
                except ValueError:
                    continue
                if p.is_file():
                    out[cat].append({"filename": f.name, "content": p.read_text(encoding="utf-8")})
        return out

    async def get(self, category: str, filename: str) -> Optional[str]:
        p = self._safe(category, filename)
        return p.read_text(encoding="utf-8") if p.is_file() else None

    async def put(self, category: str, filename: str, content: str) -> None:
        p = self._safe(category, filename)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    async def delete(self, category: str, filename: str) -> None:
        self._safe(category, filename).unlink(missing_ok=True)   # absent → nothing to restore


__all__ = ["PromptStore", "InMemoryPromptStore", "FilePromptStore"]
