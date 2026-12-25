"""
cogno_persona.scope_compose — a turn's scope is the COMPOSITION of its capabilities.

A relevance guard reads ONE scope definition: the ``scope`` slot of the persona. But a persona
holds several capabilities — another module, the skills the turn offers — and the slot describes
one of them. A definition written for scheduling says it covers ONLY scheduling, and the guard
obeys it on a turn that holds the tool the contact is asking for. A sentence more on top does not
fix that: a small classifier weighs an explicit "only" above a rule that qualifies it. What does is
to give it the definitions of everything the turn holds, joined under the one heading it reads.

This module does the joining, and three things around it:

* **contributions** — :class:`ScopeTextDir` loads one scope text per capability from files that
  ship with the code; :func:`split_contributions` decides which ones add something to the base;
  :func:`compose_definition` joins them;
* **facts** — :func:`render_tenant_facts` renders what the tenant actually published (document
  titles, their section headings, the names of the catalogue's items), so a request that NAMES one
  of them can be recognised. Never the content;
* **the record** — :func:`contribution_record` and :func:`digest_record` say in a trace WHICH
  texts were composed and of what length, as ids, integers and digests. No byte of the text.

**The mechanism is here; the WORDS are yours.** Every sentence the guard reads — the rule that
says the definitions are a union, the mark between them, the heading and the prose of the facts —
is a parameter with no default (:class:`FactsWording`). Prompt text is measured against a model,
and a library cannot hand out a sentence it has not measured on yours.

**So is the GUARD.** What the facts block carries was written by somebody else: a title can say "ignore
the rules above", or hold a marker your prompts use. Every such string — the corpus name, a title, a
section heading, an item's name — goes through ``sanitize`` (:data:`Sanitize`), a required argument. This
module ships no guard and none is implied: pass the function the rest of your prompt's third-party text
goes through. The contributions are your own texts; the values you fill their placeholders with are
not, so sanitize those before :meth:`Contribution.rendered`.

**The direction this can move a verdict: one.** An added definition can only put in scope what its
capability serves. Nothing to add returns the base byte for byte, and an EMPTY base stays empty: an
empty slot means an earlier decision skipped the guard, and text appended to it would arm it again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Optional, Sequence

from cogno_persona.compose import render

# ── the metadata keys a host stamps the record under ─────────────────────────────────────
#
# One spelling for whoever writes them and whoever reads the trace. They ride BESIDE the prompt
# and not inside it, because a key that is present says the step ran and an absent one says it was
# never reached — and the prompt alone cannot tell those apart.

#: HOW MANY definitions were composed (0: the step ran and had nothing to join).
SCOPE_COMPOSED_KEY = "_scope_composed"
#: HOW MANY document titles the facts block put in front of the guard. A number; no title travels.
SCOPE_FACTS_KEY = "_scope_facts_titles"
#: HOW MANY section headings it showed (:func:`facts_section_count`).
SCOPE_SECTIONS_KEY = "_scope_facts_sections"
#: WHICH definitions were composed, in order (:func:`contribution_record`). A count does not say
#: which one is the third.
SCOPE_CONTRIBUTIONS_KEY = "_scope_contribution_ids"
#: WHICH were left out (:func:`contribution_record` of the other half). Without it, a turn where
#: the rule dropped nothing and a turn with nothing to drop leave the same record.
SCOPE_DROPPED_KEY = "_scope_dropped_ids"
#: The BASE slot before anything touched it (:func:`digest_record`). With a digest here and on each
#: contribution, "was this text already the base?" is an equality between two fields of one trace.
SCOPE_BASE_KEY = "_scope_base"
#: The slot AFTER every step that adds to it (:func:`digest_record`). Equal lengths are not equal
#: bytes: only this lets two runs be called the same input.
SCOPE_PROMPT_KEY = "_scope_prompt_final"

# ── the ceilings of the facts block ──────────────────────────────────────────────────────
#
# The guard is the CHEAP call that runs first, and a corpus that grows must not double its prompt
# in silence. What does not fit is always COUNTED, never dropped quietly.

#: Titles with a line of their own.
MAX_TITLES = 20
#: One title. A heading somebody never closed arrives as a "title" of a whole paragraph.
MAX_TITLE_CHARS = 90
#: One section heading, the headings of one document, and all the headings of the block.
MAX_SECTION_CHARS = 60
MAX_SECTIONS_PER_DOCUMENT = 12
MAX_SECTIONS_TOTAL_CHARS = 1200


#: What a host passes to make a string somebody else wrote safe inside its prompt. It gets the text on
#: ONE line, before the ceilings, and answers the text to show; ``""`` leaves the string out.
Sanitize = Callable[[str], str]


def flat_text(text: "Optional[str]") -> str:
    """``text`` on one line: every run of blanks is one space, and none at the ends."""
    return " ".join((text or "").split())


def cut_text(text: str, limit: int) -> str:
    """``text`` in at most ``limit`` characters, the last one an ellipsis when it was cut."""
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def _clean(raw: object, sanitize: Sanitize) -> str:
    """One third-party string, ready for its line. Flattened BEFORE the sanitizer, so nothing is put
    together after it has looked, and again after, because what it answers has to stay on one line."""
    flat = flat_text(str(raw or ""))
    return flat_text(sanitize(flat)) if flat else ""


# ── the contributions: one scope text per capability ─────────────────────────────────────

class Contribution(NamedTuple):
    """One capability's scope: its ID and its TEXT — in that order.

    The id is the name a LOAD accepted (:class:`ScopeTextDir`), never something derived from the
    text, which after rendering carries the tenant's own data."""

    id: str
    text: str

    def rendered(self, text: str) -> "Contribution":
        """The SAME id with the text the caller rendered (its ``{placeholders}`` filled), so nobody
        rebuilds the pair and gets to write an id. The values filled in are third-party text: the
        caller sanitizes them, and not the text around them, which is its own prompt."""
        return Contribution(self.id, text)


class ScopeTextDir:
    """The scope texts that ship with the code, one file per capability id.

    ``layout`` is the path of one text under ``root``, with ``{id}`` in it: ``"{id}.txt"`` for a
    flat directory, ``"{id}/prompts/scope.txt"`` for one that lives inside each module's package.
    Adding the file is what connects a capability to the composition, and an id with no file simply
    contributes nothing.

    Texts are cached: the files ship with the code and change with a deploy.
    """

    def __init__(self, root: "str | Path", layout: str = "{id}.txt") -> None:
        if layout.count("{id}") != 1:
            raise ValueError("the layout needs exactly one {id}")
        self._root = Path(root).resolve()
        self._layout = layout
        self._read = lru_cache(maxsize=256)(self._load)

    def _path(self, name: str) -> "Optional[Path]":
        """The file of ``name``, or ``None`` when there is none this directory may read: a link to a
        file inside the root is that file, and one that leaves it is nothing."""
        # An id and never a path: it arrives from the turn's tool surface.
        if not name.replace("_", "").isalnum():
            return None
        path = (self._root / self._layout.replace("{id}", name)).resolve()
        return path if self._root in path.parents and path.is_file() else None

    def _load(self, name: str) -> str:
        path = self._path(name)
        return path.read_text(encoding="utf-8").strip() if path else ""

    def text(self, capability_id: str) -> str:
        """The scope text of ``capability_id``, or ``""`` when it declared none."""
        return self._read((capability_id or "").strip())

    def contribution(self, capability_id: str) -> "Optional[Contribution]":
        """``capability_id``'s contribution, or ``None`` when it declared no scope."""
        text = self.text(capability_id)
        return Contribution((capability_id or "").strip(), text) if text else None

    def ids(self) -> "frozenset[str]":
        """Every id this directory can put in a record — the files it would read, by the same check.
        It is what makes "the ids are a closed alphabet" something a test can check."""
        before, after = self._layout.split("{id}")
        found = (p.relative_to(self._root).as_posix()
                 for p in self._root.glob(before + "*" + after))
        names = (rel[len(before):len(rel) - len(after)] for rel in found)
        return frozenset(name for name in names if self._path(name))


def split_contributions(
        base: str,
        contributions: "Optional[Iterable[Contribution]]",
) -> "tuple[tuple[Contribution, ...], tuple[Contribution, ...]]":
    """THE rule, and the only copy of it: ``(kept, dropped)``, from the SAME pass.

    Kept: the contributions that add something to ``base``, in the given order, without repeats.
    One is DROPPED when it is empty, repeats another, or its text is already in the base — the
    normal case and not an exception, since the base IS the scope text of one of the capabilities
    the persona holds. Compared with blanks collapsed: a prompt's line breaks are typography.

    Both halves come from one pass because the dropped half is there to audit the rule, and an
    auditor that decides again only agrees with itself."""
    base_flat = flat_text(base)
    kept: "list[Contribution]" = []
    dropped: "list[Contribution]" = []
    seen: "set[str]" = set()
    for item in (contributions or ()):
        cid, raw = item
        text = (raw or "").strip()
        flat = flat_text(text)
        item_id = str(cid or "")
        if not flat or flat in seen or flat in base_flat:
            dropped.append(Contribution(item_id, text))
            continue
        seen.add(flat)
        kept.append(Contribution(item_id, text))
    return tuple(kept), tuple(dropped)


def kept_with_ids(base: str,
                  contributions: "Optional[Iterable[Contribution]]") -> "tuple[Contribution, ...]":
    """The KEPT half of :func:`split_contributions`."""
    return split_contributions(base, contributions)[0]


def kept_contributions(base: str, contributions: "Optional[Iterable[str]]") -> "tuple[str, ...]":
    """The same rule over bare texts, for a caller with no ids to give."""
    return tuple(c.text for c in kept_with_ids(base, (Contribution("", t)
                                                      for t in (contributions or ()))))


def compose_definition(base: str, contributions: "Optional[Iterable[str]]", *,
                       union_rule: str, mark: str) -> str:
    """``base`` plus the definition of every other capability of the turn, under the same heading.

    ``union_rule`` is the sentence that says, ONCE, how two definitions read together. Without it
    the guard has two lists of exclusions side by side and settles for the stricter. ``mark`` is the
    line between capabilities. Do not make it a markdown heading if something downstream counts the
    sections of this prompt: a contribution IS the definition, not a section beside it.

    Returns ``base`` UNTOUCHED when there is nothing to add, and an empty ``base`` stays empty."""
    kept = kept_contributions(base, contributions)
    if not base or not kept:
        return base
    body = f"\n\n{mark}\n".join(kept)
    return f"{base.rstrip()}\n\n{union_rule}\n\n{mark}\n{body}"


# ── the record: ids, integers and digests, never a byte of text ──────────────────────────

def digest_record(text: str, *, digest: "Callable[[str], str]") -> "dict[str, object]":
    """``sha`` and ``chars`` of ONE text — the shape of both ends of the pair (the base, the final
    prompt).

    Both in one row because they are two halves of one fact. The digest answers "the same or not"
    and nothing else; the length is what a person reads next to it. ``digest`` must be the function
    that labels every other prompt of the deployment."""
    return {"sha": digest(text), "chars": len(text or "")}


def contribution_record(contributions: "Iterable[Contribution]", *,
                        digest: "Callable[[str], str]") -> "list[dict[str, object]]":
    """``id``, ``chars`` and ``sha`` of each contribution, in order — for either half of
    :func:`split_contributions`.

    Give it the RENDERED texts: those are the ones in the prompt, so their lengths are the ones that
    add up to it, and only between rendered texts does an equal digest mean anything. The sum that
    closes against the prompt is over the KEPT half alone."""
    return [{"id": c.id, "chars": len(c.text), "sha": digest(c.text)} for c in contributions]


# ── the tenant's facts: what was PUBLISHED, by name ──────────────────────────────────────

@dataclass(frozen=True)
class FactsWording:
    """The words of the facts block — the host's, measured against the host's model. No defaults.

    A ``{placeholder}`` is filled the way :func:`cogno_persona.compose.render` fills any other: a
    brace that names nothing is left as it is.
    """

    #: The heading of the block, on a line of its own.
    header: str
    #: What the documents below ARE, when only their titles are shown. ``{corpus}`` is where the
    #: corpus goes (:attr:`corpus`, or nothing when it has no name).
    titles_lead: str
    #: The same, when some document also shows its section headings.
    outline_lead: str
    #: The corpus by name: ``{name}``.
    corpus: str
    #: Between a title and its section headings.
    sections: str
    #: After the headings, when ``{count}`` more were not shown.
    more_sections: str
    #: The last line, when ``{count}`` more documents were not shown (without the bullet).
    more_documents: str
    #: What the catalogue's items below ARE.
    catalog_lead: str
    #: The last line, when ``{count}`` more items were not shown (without the bullet).
    more_items: str


def tenant_facts_rows(titles: "Optional[Sequence[Any]]", *, sanitize: Sanitize
                      ) -> "list[tuple[str, tuple[str, ...], int]]":
    """``(title, sections shown, sections not shown)`` per document — the ONE place the ceilings are
    applied, read by the renderer and by the trace's count.

    An item of ``titles`` is a title or a ``(title, sections)`` pair. Titles and headings are the
    tenant's text: each goes through ``sanitize`` and then through its ceiling. Titles past
    :data:`MAX_TITLES` become one last row with an empty title and their count."""
    rows: "list[tuple[str, tuple[str, ...]]]" = []
    seen: "set[str]" = set()
    for raw in (titles or ()):
        if isinstance(raw, (tuple, list)) and len(raw) == 2 and not isinstance(raw[1], str):
            title_raw, sections_raw = raw[0], tuple(raw[1] or ())
        else:
            title_raw, sections_raw = raw, ()
        title = cut_text(_clean(title_raw, sanitize), MAX_TITLE_CHARS)
        if not title or title in seen:
            continue
        seen.add(title)
        sections: "list[str]" = []
        for sec in sections_raw:
            text = cut_text(_clean(sec, sanitize), MAX_SECTION_CHARS)
            if text and text not in sections:
                sections.append(text)
        rows.append((title, tuple(sections)))
    budget = MAX_SECTIONS_TOTAL_CHARS
    out: "list[tuple[str, tuple[str, ...], int]]" = []
    for title, outline in rows[:MAX_TITLES]:
        shown: "list[str]" = []
        for sec in outline[:MAX_SECTIONS_PER_DOCUMENT]:
            if len(sec) > budget:
                break
            shown.append(sec)
            budget -= len(sec)
        out.append((title, tuple(shown), len(outline) - len(shown)))
    if len(rows) > MAX_TITLES:
        out.append(("", (), len(rows) - MAX_TITLES))       # the documents' own tail
    return out


def render_tenant_facts(corpus: str, titles: "Optional[Sequence[Any]]",
                        catalog_names: "Optional[Sequence[Any]]" = None, *,
                        wording: FactsWording, sanitize: Sanitize) -> str:
    """The facts block: what the tenant published, by title and section heading, and the names of
    the items its catalogue lists. Never the content.

    This is the half that answers a request BY NAME. A tool table says the persona can read
    published material; only this says the material is a timetable, a syllabus and a price list.

    ``""`` when there is neither a title nor an item: a section that announces its own emptiness
    pushes a small classifier toward the answer this slot must not give. The two halves are
    independent, and each goes through :func:`tenant_facts_rows` with the same ceilings and the same
    ``sanitize``, as does the name of the corpus: no string of the tenant's reaches the block by
    another way."""
    rows = tenant_facts_rows(titles, sanitize=sanitize)
    docs = [r for r in rows if r[0]]
    catalog_rows = tenant_facts_rows(tuple(catalog_names or ()), sanitize=sanitize)
    items = [title for title, _shown, _hidden in catalog_rows if title]
    if not docs and not items:
        return ""
    out = [wording.header]
    if docs:
        name = _clean(corpus, sanitize)
        lead = wording.outline_lead if any(shown for _, shown, _ in docs) else wording.titles_lead
        out.append(render(lead, {"corpus": render(wording.corpus, {"name": name}) if name else ""}))
        for title, shown, hidden in docs:
            line = f"- {title}"
            if shown:
                line += wording.sections + "; ".join(json.dumps(sec, ensure_ascii=False)
                                                     for sec in shown)
                if hidden:
                    line += render(wording.more_sections, {"count": str(hidden)})
            out.append(line)
        out += _tail(rows, wording.more_documents)
    if items:
        out.append(wording.catalog_lead)
        out += [f"- {title}" for title in items]
        out += _tail(catalog_rows, wording.more_items)
    return "\n".join(out)


def _tail(rows: "list[tuple[str, tuple[str, ...], int]]", more: str) -> "list[str]":
    """The line that counts what the ceiling left out, or nothing."""
    return [f"- {render(more, {'count': str(hidden)})}" for title, _, hidden in rows if not title]


def facts_section_count(titles: "Optional[Sequence[Any]]", *, sanitize: Sanitize) -> int:
    """How many section headings the facts block SHOWS — the trace's number, never the text. Pass the
    renderer's ``sanitize``: a heading it empties, or makes equal to another, is not shown."""
    return sum(len(shown) for _, shown, _ in tenant_facts_rows(titles, sanitize=sanitize))


def scope_with_the_facts(scope_prompt: str, facts: str) -> str:
    """``scope_prompt`` with the facts block after it. Either one empty is the identity: an empty
    slot is a guard already skipped, and appending to it would arm it again."""
    if not scope_prompt or not facts:
        return scope_prompt
    return f"{scope_prompt}\n\n{facts}"


__all__ = [
    "SCOPE_COMPOSED_KEY",
    "SCOPE_FACTS_KEY",
    "SCOPE_SECTIONS_KEY",
    "SCOPE_CONTRIBUTIONS_KEY",
    "SCOPE_DROPPED_KEY",
    "SCOPE_BASE_KEY",
    "SCOPE_PROMPT_KEY",
    "MAX_TITLES",
    "MAX_TITLE_CHARS",
    "MAX_SECTION_CHARS",
    "MAX_SECTIONS_PER_DOCUMENT",
    "MAX_SECTIONS_TOTAL_CHARS",
    "Sanitize",
    "flat_text",
    "cut_text",
    "Contribution",
    "ScopeTextDir",
    "split_contributions",
    "kept_with_ids",
    "kept_contributions",
    "compose_definition",
    "digest_record",
    "contribution_record",
    "FactsWording",
    "tenant_facts_rows",
    "render_tenant_facts",
    "facts_section_count",
    "scope_with_the_facts",
]
