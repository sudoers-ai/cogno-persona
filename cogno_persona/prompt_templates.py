"""
cogno_persona.prompt_templates — the TEMPLATE behind a prompt's digest, never the rendered text.

A trace that carries a digest per prompt layer lets a reader say "these two replies ran the same
prompt" and "the prompt changed between them". What is missing is the step from the digest to the
TEXT — and it cannot be the rendered text, because a rendered prompt carries a real contact: a
name and an e-mail substituted into the slots. A long-lived table of rendered prompts would be
personal data in a place a contact's deletion request does not know to reach.

So what is stored is the TEMPLATE: the shipped slot text and the tenant's own configuration, with
the CONTACT placeholders left literal (``{identity_label}`` stays ``{identity_label}``). Two
things follow, and both are the point:

* the digest groups turns by CONFIGURATION, not by person — one row per deployment state, not one
  per conversation — and
* the text behind it holds nothing a contact could ask to have forgotten.

The caveat, stated once: if a reply went wrong because of the FILLED value — a wrong name —
the template will not show it. This store answers "which prompt was this deployment running".

**Content-addressed, and the store checks it.** ``remember`` refuses a text whose digest is not
the one it is filed under (:func:`check_addressed`): a wrong text behind a digest is worse than no
text, because a reader would trust it. The digest itself is a parameter and has no default. It
must be the SAME function that labelled the turn — two layers naming one text differently make the
labels incomparable — and this library does not own that function.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Mapping, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

#: Names one prompt text: the same function that labels the turns.
Digest = Callable[[str], str]

#: The layers, in the words a TRACE uses for them. The persona SLOT names differ in two places
#: (``system`` is what the ``ego`` layer runs, ``limits`` what the ``judge`` reads).
PROMPT_LAYERS: "tuple[str, ...]" = ("ego", "scope", "judge", "voice")

# ── why a turn carries no prompt label ───────────────────────────────────────────────────
#
# A trace that simply OMITS an empty label makes two different facts look the same: a turn that
# ran under an override of the system prompt — where dropping the persona's digests is
# DELIBERATE, because they would label a prompt the turn did not run — and a turn from before any
# label existed. So the turn says WHICH silence it is, at the only place that knows.
PROMPT_VERSIONED = "versioned"              # digests stamped; the trace links to a template
PROMPT_CUSTOM_OVERRIDE = "custom_override"  # a system prompt replaced the persona's prompts
PROMPT_UNLABELLED = "unlabelled"            # no digest was available for this turn
#: Closed in both directions: every reason :func:`prompt_provenance` can answer is listed here,
#: and every reason listed here is one it answers.
PROMPT_PROVENANCE_REASONS: "tuple[str, ...]" = (
    PROMPT_VERSIONED, PROMPT_CUSTOM_OVERRIDE, PROMPT_UNLABELLED)

#: The metadata key a host stamps the reason under, so the writer and the reader spell it once.
PROMPT_PROVENANCE = "prompt_provenance"


def prompt_provenance(prompt_shas: "Optional[Mapping[str, str]]",
                      system_prompt: "Optional[str]") -> str:
    """Why this turn does (or does not) carry prompt labels — one of
    :data:`PROMPT_PROVENANCE_REASONS`.

    The override is checked FIRST and that order is the contract: on an override turn the
    persona's digests may well have been computed, and stamping them would label a prompt the
    turn did not run. A turn with no reason at all is one recorded before the reason existed;
    that is the absence of an answer, so it is not a member here."""
    if system_prompt:
        return PROMPT_CUSTOM_OVERRIDE
    return PROMPT_VERSIONED if prompt_shas else PROMPT_UNLABELLED


#: How often ``last_seen`` is bumped per (tenant, digest) per process. A busy tenant renders the
#: same handful of templates on every turn; five minutes is coarse enough to cost nothing and fine
#: enough that "last used" still means today.
REMEMBER_EVERY_S = 300.0


@dataclass(frozen=True)
class PromptTemplateRef:
    """One stored template, WITHOUT its text — what a listing returns."""

    sha: str
    layer: str
    first_seen: datetime
    last_seen: datetime
    length: int


@dataclass(frozen=True)
class PromptTemplate(PromptTemplateRef):
    """One stored template, with its text — what ``get`` returns."""

    text: str = ""


def as_utc(now: Optional[datetime]) -> datetime:
    """An aware UTC instant; ``None`` is this one. A naive ``now`` is READ as UTC rather than
    refused: this rides a best-effort path, where raising would cost a row and a wrong offset
    costs less than a missing sighting."""
    if now is None:
        return datetime.now(timezone.utc)
    return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)


def check_addressed(layer: str, sha: str, text: str, *, digest: Digest) -> None:
    """Refuse a row that would lie. Every adapter calls it, so the rule cannot drift."""
    if layer not in PROMPT_LAYERS:
        raise ValueError(f"unknown prompt layer {layer!r}; one of {PROMPT_LAYERS}")
    if not sha or not text:
        raise ValueError("a prompt template needs both a sha and a text")
    if digest(text) != sha:
        raise ValueError(f"text is not the one behind sha {sha!r} (content-addressed store)")


@runtime_checkable
class PromptTemplateStore(Protocol):
    """Tenant-scoped, content-addressed prompt templates. Async — a real adapter does I/O."""

    async def remember(self, tenant_id: str, layer: str, sha: str, text: str, *,
                       now: Optional[datetime] = None) -> None:
        """Idempotent upsert by ``(tenant_id, sha)``: the text is written ONCE, ``first_seen``
        is kept, ``last_seen`` is bumped (never moved backwards)."""
        ...

    async def get(self, tenant_id: str, sha: str) -> Optional[PromptTemplate]: ...

    async def list(self, tenant_id: str, *, layer: Optional[str] = None,
                   limit: int = 100) -> list[PromptTemplateRef]:
        """Newest ``last_seen`` first."""
        ...


class InMemoryPromptTemplateStore:
    """Process-local store — dev/tests."""

    def __init__(self, digest: Digest) -> None:
        self._digest = digest
        self._rows: dict[str, dict[str, PromptTemplate]] = {}

    async def remember(self, tenant_id: str, layer: str, sha: str, text: str, *,
                       now: Optional[datetime] = None) -> None:
        check_addressed(layer, sha, text, digest=self._digest)
        ts = as_utc(now)
        rows = self._rows.setdefault(tenant_id, {})
        old = rows.get(sha)
        if old is None:
            rows[sha] = PromptTemplate(sha=sha, layer=layer, first_seen=ts, last_seen=ts,
                                       length=len(text), text=text)
            return
        # Text, layer and first sighting are the OLD row's; only the last sighting moves, and only
        # forward — a replayed older ``now`` must not rewind what a later turn already said.
        rows[sha] = PromptTemplate(sha=old.sha, layer=old.layer, first_seen=old.first_seen,
                                   last_seen=max(old.last_seen, ts), length=old.length,
                                   text=old.text)

    async def get(self, tenant_id: str, sha: str) -> Optional[PromptTemplate]:
        return self._rows.get(tenant_id, {}).get(sha)

    async def list(self, tenant_id: str, *, layer: Optional[str] = None,
                   limit: int = 100) -> list[PromptTemplateRef]:
        rows = [r for r in self._rows.get(tenant_id, {}).values()
                if layer is None or r.layer == layer]
        rows.sort(key=lambda r: (r.last_seen, r.sha), reverse=True)
        return [PromptTemplateRef(sha=r.sha, layer=r.layer, first_seen=r.first_seen,
                                  last_seen=r.last_seen, length=r.length)
                for r in rows[:max(1, int(limit))]]


class TemplateRecorder:
    """Best-effort, throttled ``remember`` for every layer a turn rendered.

    Best-effort because it runs INSIDE the turn: a store that is down must cost a log line, never
    the reply. Throttled per ``(tenant, sha)`` so a busy tenant does not write the same rows on
    every turn (:data:`REMEMBER_EVERY_S`). The throttle is per PROCESS and bounded (``max_keys``),
    so a long-lived worker serving many tenants does not grow a map forever.
    """

    def __init__(self, store: PromptTemplateStore, *, every_s: float = REMEMBER_EVERY_S,
                 now: Callable[[], float] = time.monotonic, max_keys: int = 4096) -> None:
        self._store = store
        self._every = float(every_s)
        self._now = now
        self._max = max(1, int(max_keys))
        self._seen: "OrderedDict[tuple[str, str], float]" = OrderedDict()

    def _due(self, key: "tuple[str, str]") -> bool:
        t = self._now()
        last = self._seen.get(key)
        if last is not None and self._every > 0 and (t - last) < self._every:
            return False
        self._seen[key] = t
        self._seen.move_to_end(key)
        while len(self._seen) > self._max:
            self._seen.popitem(last=False)
        return True

    async def remember_all(self, tenant_id: str, templates: "Mapping[str, tuple[str, str]]", *,
                           now: Optional[datetime] = None) -> int:
        """``templates`` is ``{layer: (sha, text)}``. Returns how many rows were WRITTEN this call
        — 0 means every layer was throttled, empty, or failed. A failure is logged with the
        exception's CLASS and nothing it says: a database error quotes the row it refused, and
        here that row is the prompt."""
        if not tenant_id:
            return 0
        written = 0
        for layer, (sha, text) in templates.items():
            if not sha or not text:
                continue
            if not self._due((tenant_id, sha)):
                continue
            try:
                await self._store.remember(tenant_id, layer, sha, text, now=now)
                written += 1
            except Exception as exc:  # noqa: BLE001 — provenance must never be why a turn dies
                # Forget the sighting so the next turn retries instead of waiting a window.
                self._seen.pop((tenant_id, sha), None)
                logger.warning(
                    "event=prompt_template_remember_failed tenant=%s layer=%s sha=%s error=%s",
                    tenant_id, layer, sha, type(exc).__name__)
        return written


__all__ = [
    "Digest",
    "PROMPT_LAYERS",
    "PROMPT_VERSIONED",
    "PROMPT_CUSTOM_OVERRIDE",
    "PROMPT_UNLABELLED",
    "PROMPT_PROVENANCE_REASONS",
    "PROMPT_PROVENANCE",
    "REMEMBER_EVERY_S",
    "prompt_provenance",
    "PromptTemplateRef",
    "PromptTemplate",
    "as_utc",
    "check_addressed",
    "PromptTemplateStore",
    "InMemoryPromptTemplateStore",
    "TemplateRecorder",
]
