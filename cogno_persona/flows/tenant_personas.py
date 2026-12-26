"""
cogno_persona.flows.tenant_personas — one company's own settings for one persona.

A company never edits the prompt a persona ships with. It keeps a ROW beside it: whether the persona
is on, the rules it adds, the name and the voice it gives. The catalogue of personas (which exist,
what each one is) stays with the host; a row overlays one entry of it, for one company.

:class:`TenantPersonaStore` is the port, with an in-memory default. Around it are the doors that
change a FEW fields and keep the rest: :func:`set_persona_faces` and :func:`set_engage_texts`. They
never create a row, because a row born from two fields would switch the persona on with every other
setting empty. Each reads the row, replaces those fields and writes it back: two writers at the same
moment, and the last one wins.

**The words are the host's.** Some lines of a prompt may be written by the company in its own words.
Which ones, their default, how long they may be and what is refused arrive as :class:`LineRules`. This
module holds no line and judges none.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Tuple, runtime_checkable

from cogno_persona.flows._ids import is_named


@dataclass(frozen=True)
class TenantPersona:
    """One company's settings for one persona. An empty text means "as the catalogue, or the host,
    has it". What the company wrote stays out of the ``repr``."""

    tenant_id: str
    persona_id: str
    description: str = field(default="", repr=False)
    is_enabled: bool = True
    #: Rules added at the END of the persona's prompt, on every turn.
    custom_rules: str = field(default="", repr=False)
    #: The persona never answers with a voice note.
    is_text_only: bool = False
    #: How to receive a contact on the first turns with this persona, in prose.
    onboarding_rules: str = field(default="", repr=False)
    #: What to ask that contact, DECLARED: a JSON list the host parses. Prose can only be repeated; a
    #: declared item can be pending, and stops being asked when it is answered.
    onboarding_items: str = field(default="", repr=False)
    #: The strongest class of model this persona may reach. Empty: the catalogue's own ceiling.
    max_complexity: str = ""
    #: Offer the tool that calls a person ONLY on a turn where the contact asked for one.
    handoff_only_on_request: bool = False
    #: The persona's own name and grammatical gender. Empty: the company's.
    display_name: str = field(default="", repr=False)
    gender: str = ""
    #: The personality the company declared, a comma-separated list of the host's trait names.
    traits: str = ""
    #: What to say on the turn the declared items are all answered. Empty: nothing of its own.
    end_of_cycle_prompt: str = field(default="", repr=False)
    #: Declared settings, the text that :func:`cogno_persona.config_keys.sanitize_config_keys` reads.
    config_keys: str = field(default="", repr=False)
    #: E-mail templates (a JSON list) and how those e-mails look (a JSON object).
    email_templates: str = field(default="", repr=False)
    email_appearance: str = field(default="", repr=False)
    #: One text for every turn in a group, where many people read at once.
    group_prompt: str = field(default="", repr=False)
    #: The terms only this persona uses.
    glossary: str = field(default="", repr=False)
    #: Polls the persona may send as they were declared, a JSON list. The model writes none.
    poll_items: str = field(default="", repr=False)
    #: May the persona look at images, and with which instructions.
    vision_enabled: bool = True
    vision_prompt: str = field(default="", repr=False)
    #: May a group talk to this persona about anything? ``None``: as the catalogue has it.
    group_any_subject: Optional[bool] = None
    #: Name the document an answer came from.
    source_line_enabled: bool = True
    #: In a group: join a conversation nobody called it to, and pick up a question left open.
    #: Read them through :func:`persona_faces`.
    group_chatty: bool = False
    group_curious: bool = False
    #: The company's own words for the lines those two use, as :class:`LineRules` stores them.
    group_engage_texts: str = field(default="", repr=False)


@runtime_checkable
class TenantPersonaStore(Protocol):
    """``(tenant_id, persona_id)`` → a :class:`TenantPersona`. Async: a real adapter does I/O."""

    async def list_personas(self, tenant_id: str) -> "List[TenantPersona]": ...

    async def get(self, tenant_id: str, persona_id: str) -> "Optional[TenantPersona]": ...

    async def upsert(self, tp: TenantPersona) -> None:
        """Write the WHOLE row."""
        ...

    async def set_enabled(self, tenant_id: str, persona_id: str,
                          enabled: bool) -> "Optional[TenantPersona]":
        """Switch a row on or off and return it; ``None`` when there is no row."""
        ...

    async def learning_rows(self, tenant_id: str) -> "Dict[str, str]":
        """``{persona_id: text}`` of what each persona keeps about what it learns, the empty ones left
        out. Apart from the row on purpose: a save of the whole form cannot lose what it does not
        know."""
        ...

    async def write_learning(self, tenant_id: str, persona_id: str, learning: str) -> bool:
        """Write that text; ``False`` when the persona has no row."""
        ...


class InMemoryTenantPersonaStore:
    """Process-local :class:`TenantPersonaStore`. Default for tests and development."""

    def __init__(self) -> None:
        self._by_key: "Dict[Tuple[str, str], TenantPersona]" = {}
        self._learning: "Dict[Tuple[str, str], str]" = {}

    async def list_personas(self, tenant_id: str) -> "List[TenantPersona]":
        return [row for (tenant, _), row in self._by_key.items() if tenant == tenant_id]

    async def get(self, tenant_id: str, persona_id: str) -> "Optional[TenantPersona]":
        return self._by_key.get((tenant_id, persona_id))

    async def upsert(self, tp: TenantPersona) -> None:
        if not is_named(tp.tenant_id) or not is_named(tp.persona_id):
            raise ValueError("a row needs a tenant_id and a persona_id")
        self._by_key[(tp.tenant_id, tp.persona_id)] = tp

    async def set_enabled(self, tenant_id: str, persona_id: str,
                          enabled: bool) -> "Optional[TenantPersona]":
        _switch(enabled, "enabled")
        row = self._by_key.get((tenant_id, persona_id))
        if row is None:
            return None
        row = replace(row, is_enabled=enabled)
        self._by_key[(tenant_id, persona_id)] = row
        return row

    async def learning_rows(self, tenant_id: str) -> "Dict[str, str]":
        return {persona: text for (tenant, persona), text in self._learning.items()
                if tenant == tenant_id and text}

    async def write_learning(self, tenant_id: str, persona_id: str, learning: str) -> bool:
        if (tenant_id, persona_id) not in self._by_key:
            return False
        self._learning[(tenant_id, persona_id)] = learning
        return True


def _switch(value: Any, name: str) -> bool:
    """``value`` when it is a boolean. Anything else is refused and not read as one: ``"false"`` is a
    text that is true."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be True or False")
    return value


async def _row_of(store: TenantPersonaStore, tenant_id: str, persona_id: str) -> "Optional[TenantPersona]":
    """The stored row, or ``None``. A row that says it is of another company, or of another persona,
    is not the answer to this question: writing it back would change somebody else's."""
    row = await store.get(tenant_id, persona_id)
    if row is None or (row.tenant_id, row.persona_id) != (tenant_id, persona_id):
        return None
    return row


# ── speaking in a group without being called ─────────────────────────────────────────────────────


def persona_faces(row: Any) -> "Tuple[bool, bool]":
    """``(group_chatty, group_curious)`` of a persona's row. On only for the literal ``True``: no row,
    and any other value, is off."""
    return getattr(row, "group_chatty", False) is True, getattr(row, "group_curious", False) is True


async def read_persona_faces(store: TenantPersonaStore, tenant_id: str,
                             persona_id: str) -> "Tuple[bool, bool, bool]":
    """``(group_chatty, group_curious, exists)`` of the stored row; all three ``False`` when there is
    none."""
    row = await _row_of(store, tenant_id, persona_id)
    return (*persona_faces(row), row is not None)


async def set_persona_faces(store: TenantPersonaStore, tenant_id: str, persona_id: str, *,
                            group_chatty: "Optional[bool]" = None,
                            group_curious: "Optional[bool]" = None) -> "Optional[Tuple[bool, bool]]":
    """Set one of the two switches, or both, and keep every other field. ``None`` leaves that one as it
    is; a value that is not a boolean raises ``ValueError`` and writes nothing. Returns what is stored
    now, or ``None`` when the persona has no row."""
    given = {"group_chatty": group_chatty, "group_curious": group_curious}
    changes: "Dict[str, Any]" = {name: _switch(value, name)
                                 for name, value in given.items() if value is not None}
    row = await _row_of(store, tenant_id, persona_id)
    if row is None:
        return None
    row = replace(row, **changes)
    await store.upsert(row)
    return persona_faces(row)


# ── the company's own words for a line of a prompt ───────────────────────────────────────────────


@dataclass(frozen=True)
class LineRules:
    """The host's rules for the lines a company may write in its own words.

    * ``defaults``: ``{key: line}`` in force while the company wrote none, in the order a prompt reads
      them. The keys are the lines that can be written.
    * ``after``: ``{key: line}`` that always follows and nobody edits; ``""`` for none. Every key of
      ``defaults`` needs one, so that no screen hides a fixed line.
    * ``max_chars``: the ceiling of one line, for a screen to say.
    * ``own(stored)``: ``{key: line}`` of the company, out of the stored text. What it does not accept
      it leaves out.
    * ``merge(stored, changes)``: the text to store. It raises, with an error of the host's, for a
      line it refuses.
    """

    defaults: "Mapping[str, str]" = field(repr=False)
    after: "Mapping[str, str]" = field(repr=False)
    max_chars: int
    own: "Callable[[Any], Mapping[str, str]]" = field(repr=False)
    merge: "Callable[[Any, Any], str]" = field(repr=False)

    def __post_init__(self) -> None:
        if not set(self.defaults) <= set(self.after):
            raise ValueError("every line of defaults needs its entry in after")
        if isinstance(self.max_chars, bool) or not isinstance(self.max_chars, int) or self.max_chars < 1:
            raise ValueError("max_chars must be a whole number, 1 or more")


def engage_texts_view(row: Any, *, rules: LineRules) -> "Dict[str, Dict[str, Any]]":
    """``{key: {"text", "default", "limit", "after"}}`` for a screen, in the order of the prompt.
    ``text`` is the company's own, ``""`` while the default is in force."""
    own = rules.own(getattr(row, "group_engage_texts", ""))
    return {key: {"text": own.get(key, ""), "default": default, "limit": rules.max_chars,
                  "after": rules.after[key]}
            for key, default in rules.defaults.items()}


async def read_engage_texts(store: TenantPersonaStore, tenant_id: str, persona_id: str, *,
                            rules: LineRules) -> "Dict[str, Dict[str, Any]]":
    """:func:`engage_texts_view` of the stored row; the defaults when there is none."""
    return engage_texts_view(await _row_of(store, tenant_id, persona_id), rules=rules)


async def set_engage_texts(store: TenantPersonaStore, tenant_id: str, persona_id: str,
                           changes: "Mapping[str, str]", *,
                           rules: LineRules) -> "Optional[Dict[str, Dict[str, Any]]]":
    """Write one or more lines, keeping every other field and every line left out. ``None`` when the
    persona has no row. What ``rules.merge`` raises goes to the caller, and nothing is written."""
    row = await _row_of(store, tenant_id, persona_id)
    if row is None:
        return None
    merged = rules.merge(row.group_engage_texts, changes)
    if not isinstance(merged, str):
        raise TypeError("rules.merge must return the text to store")
    row = replace(row, group_engage_texts=merged)
    await store.upsert(row)
    return engage_texts_view(row, rules=rules)


__all__ = [
    "TenantPersona",
    "TenantPersonaStore",
    "InMemoryTenantPersonaStore",
    "persona_faces",
    "read_persona_faces",
    "set_persona_faces",
    "LineRules",
    "engage_texts_view",
    "read_engage_texts",
    "set_engage_texts",
]
