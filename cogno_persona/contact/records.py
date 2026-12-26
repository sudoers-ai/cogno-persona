"""
cogno_persona.contact.records — the store of what is kept about a person, and forgetting them.

One :class:`~cogno_persona.contact.memo.ContactRecord` holds everything this package keeps about one
person of one company. :class:`ContactRecordStore` is the port, with an in-memory default, and three
doors stand in front of it, each one asking the role first:

* :func:`read_record` answers a :class:`Reading`: the record of the person asked about, or nothing, and the
  forgetting mark of that moment;
* :func:`write_record` writes a record whole, inside its :class:`RecordLimits`, and only over the
  :class:`Reading` the writer had. It writes nothing when the record changed, or when the person was
  forgotten since, even if the writer had read nothing or an equal record is there again;
* :func:`forget_person` removes the record, reads again to see that it is gone, and says what was removed
  and what was not (:class:`Forgotten`). Only a delete that ended well and a read that finds nothing are
  ``complete``.

A computed profile (:mod:`cogno_persona.contact.profile`, :mod:`cogno_persona.contact.attention`) is not
stored here. A host that keeps one forgets it too.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from typing import (Any, Awaitable, Callable, Dict, List, Optional, Protocol, Sequence, Tuple,
                    runtime_checkable)

from cogno_persona.contact._checks import is_named, well_formed_items, whole
from cogno_persona.contact.access import FORGET, READ, WRITE, ContactAccess, ContactRefused
from cogno_persona.contact.memo import ContactRecord, learned_place


@runtime_checkable
class ContactRecordStore(Protocol):
    """``(tenant_id, person_id)`` → a :class:`ContactRecord`. Async: a real adapter does I/O. Every
    method RAISES when it cannot tell; none of them answers "nothing" for "I do not know"."""

    async def get(self, tenant_id: str, person_id: str) -> "Optional[ContactRecord]":
        """The record, or ``None`` when nothing is kept about that person."""
        ...

    async def forget_mark(self, tenant_id: str, person_id: str) -> int:
        """A whole number that every :meth:`delete` of that person makes larger, and nothing makes smaller.
        One for the whole company will do, and then nothing is kept that names who was forgotten."""
        ...

    async def replace(self, before: "Optional[ContactRecord]", after: ContactRecord, *, mark: int) -> bool:
        """In ONE step: write ``after`` if what is stored for its company and person equals ``before``
        (``None``: nothing is stored) and their :meth:`forget_mark` is still ``mark``. ``False`` when
        either is not, with nothing written."""
        ...

    async def delete(self, tenant_id: str, person_id: str) -> None:
        """In ONE step: remove every part of that person's record and move their :meth:`forget_mark`.
        Nothing there is not an error, and the mark moves all the same."""
        ...


class InMemoryContactRecordStore:
    """Process-local :class:`ContactRecordStore`. Default for tests and development. What it hands out is
    a copy: changing it changes nothing here. The forgetting mark is one for each company."""

    def __init__(self) -> None:
        self._by_key: "Dict[Tuple[str, str], ContactRecord]" = {}
        self._marks: "Dict[str, int]" = {}

    async def get(self, tenant_id: str, person_id: str) -> "Optional[ContactRecord]":
        return deepcopy(self._by_key.get((tenant_id, person_id)))

    async def forget_mark(self, tenant_id: str, person_id: str) -> int:
        return self._marks.get(tenant_id, 0)

    async def replace(self, before: "Optional[ContactRecord]", after: ContactRecord, *, mark: int) -> bool:
        if not is_named(after.tenant_id) or not is_named(after.person_id):
            raise ValueError("a record needs a tenant_id and a person_id")
        key = (after.tenant_id, after.person_id)
        if self._by_key.get(key) != before or self._marks.get(after.tenant_id, 0) != mark:
            return False
        self._by_key[key] = deepcopy(after)
        return True

    async def delete(self, tenant_id: str, person_id: str) -> None:
        self._by_key.pop((tenant_id, person_id), None)
        self._marks[tenant_id] = self._marks.get(tenant_id, 0) + 1


# ── reading and writing ──────────────────────────────────────────────────────────────────────────


class ContactStoreError(Exception):
    """The store failed. Carries the class of what it raised and no text: the error of a database quotes
    the row it refused, and here that row is about a person."""


async def _asked(ask: "Callable[..., Awaitable[Any]]", access: ContactAccess) -> "Tuple[Any, str]":
    """``(answer, "")`` about the person, or ``(None, class of the error)`` when the store cannot tell."""
    try:
        return await ask(access.tenant_id, access.person_id), ""
    except Exception as exc:
        return None, type(exc).__name__


@dataclass(frozen=True)
class Reading:
    """What was kept about one person when somebody looked: the ``record``, ``None`` when there was none, and
    the store's forgetting ``mark``. A writer hands it back to :func:`write_record` as it is."""

    tenant_id: str
    person_id: str = field(repr=False)
    record: "Optional[ContactRecord]" = field(repr=False)
    mark: int


async def read_record(access: ContactAccess, store: ContactRecordStore) -> Reading:
    """What is kept about the person ``access`` asks about. A record the store answers for somebody else is
    not the answer to this question, and is left out. A store that fails raises
    :class:`ContactStoreError`: "I do not know" is never read as "nothing"."""
    access.require(READ)
    mark, failed = await _asked(store.forget_mark, access)      # first: a mark is never newer than its record
    row = None
    if not failed:
        row, failed = await _asked(store.get, access)
    if failed:
        raise ContactStoreError(f"the store raised {failed}")
    return Reading(access.tenant_id, access.person_id, row if access.owns(row) else None,
                   whole(mark, "the store's forgetting mark", least=0))


@dataclass(frozen=True)
class ListLimits:
    """The ceilings of one learned list, for the items said in ONE place (:func:`learned_place`): how
    many, and how many characters together."""

    items: int
    chars: int

    def __post_init__(self) -> None:
        whole(self.items, "items")
        whole(self.chars, "chars")


@dataclass(frozen=True)
class RecordLimits:
    """How much may be kept about one person. ``places`` is how many places (the private chat and each
    group) one learned list may hold items of, which makes the whole record bounded."""

    memo_chars: int
    affinity_chars: int
    memo_learned: ListLimits
    affinity_learned: ListLimits
    item_chars: int
    places: int
    tombstones: int

    def __post_init__(self) -> None:
        for name in ("memo_chars", "affinity_chars", "item_chars", "places", "tombstones"):
            whole(getattr(self, name), name)


#: An id, a digest or the name of who edited an item: longer than any real one.
_MAX_ID_CHARS = 200


def _checked_list(raw: Any, name: str, limits: ListLimits, *, item_chars: int,
                  places: int) -> "List[Dict[str, Any]]":
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{name} must be a list")
    items = well_formed_items(raw)
    if len(items) != len(raw):
        raise ValueError(f"{name} holds an item with no text")
    by_place: "Dict[Optional[str], List[int]]" = {}
    for item in items:
        if len(item["text"]) > item_chars:
            raise ValueError(f"{name} holds an item over {item_chars} characters")
        if any(len(value) > _MAX_ID_CHARS for key, value in item.items()
               if key != "text" and isinstance(value, str)):
            raise ValueError(f"{name} holds an item with a field over {_MAX_ID_CHARS} characters")
        for stamp in (item["at"], item.get("edited_at")):
            if stamp is not None and (isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                                      or not math.isfinite(stamp)):
                raise ValueError(f"{name} holds an item whose time is not a number")
        by_place.setdefault(learned_place(item), []).append(len(item["text"]))
    if len(by_place) > places:
        raise ValueError(f"{name} holds items of more than {places} places")
    for sizes in by_place.values():
        if len(sizes) > limits.items or sum(sizes) > limits.chars:
            raise ValueError(f"{name} is over {limits.items} items or {limits.chars} characters in one place")
    return items


def checked_record(record: ContactRecord, limits: RecordLimits) -> ContactRecord:
    """``record`` as it may be stored: every part of its type and inside ``limits``, and each learned item
    with its known fields only. Raises ``ValueError`` naming the part and the limit, never the text.
    Nothing is cut to fit: what to drop is the writer's to decide."""
    for name, most in (("memo", limits.memo_chars), ("affinity", limits.affinity_chars)):
        text = getattr(record, name)
        if not isinstance(text, str) or len(text) > most:
            raise ValueError(f"{name} must be a text of up to {most} characters")
    if not isinstance(record.no_group_learning, bool):
        raise ValueError("no_group_learning must be True or False")
    digests = record.learned_tombstones
    if not isinstance(digests, (list, tuple)) or len(digests) > limits.tombstones or any(
            not is_named(sha) or len(sha) > _MAX_ID_CHARS for sha in digests):
        raise ValueError(f"learned_tombstones must be a list of up to {limits.tombstones} digests")
    return replace(
        record, learned_tombstones=list(digests),
        memo_learned=_checked_list(record.memo_learned, "memo_learned", limits.memo_learned,
                                   item_chars=limits.item_chars, places=limits.places),
        affinity_learned=_checked_list(record.affinity_learned, "affinity_learned", limits.affinity_learned,
                                       item_chars=limits.item_chars, places=limits.places))


async def write_record(access: ContactAccess, store: ContactRecordStore, record: ContactRecord, *,
                       before: Reading, limits: RecordLimits) -> bool:
    """Write the whole record of the person ``access`` asks about.

    ``before`` is the :class:`Reading` the new record was decided over, taken BEFORE that work and not
    before the write. ``False``, with nothing written, when it no longer holds: somebody else wrote, or
    the store's forgetting mark moved. So who read before the person was forgotten, even if there was
    nothing to read, does not bring them back. Read again and decide again: what the person said before
    is not to be learned from any more.

    With a mark of the whole company, forgetting somebody else asks for a new reading too. A record of
    somebody else is refused (:class:`ContactRefused`), one over ``limits`` raises ``ValueError``, and a
    store that fails, :class:`ContactStoreError`."""
    access.require(WRITE)
    if not isinstance(before, Reading):
        raise TypeError("before must be the Reading that read_record answered")
    if not access.owns(record) or not access.owns(before):
        raise ContactRefused("another_contact")
    after, failed = checked_record(record, limits), ""
    try:
        written = await store.replace(before.record, after, mark=before.mark)
    except Exception as exc:
        failed = type(exc).__name__
    if failed:                              # raised here, so the store's own error is not chained to it
        raise ContactStoreError(f"the store raised {failed}")
    return written is True


# ── forgetting a person ──────────────────────────────────────────────────────────────────────────

#: The whole record, when its parts are not known.
RECORD = "record"
#: What can be removed: each part of a record, or :data:`RECORD`.
FORGET_PARTS = (*(f.name for f in fields(ContactRecord)[2:]), RECORD)
#: Why something was not removed. ``delete_failed``: the store raised, and it is still there.
#: ``still_there``: the store said nothing, and it is still there. ``unconfirmed``: nobody knows, because
#: the store could not be read afterwards, or because the delete raised and may have stopped half way,
#: with a part left where the read does not look. ``another_contact``: the store answers another person's
#: record for this one, so nothing was deleted, or nothing is known of what was.
UNREMOVED_REASONS = ("delete_failed", "still_there", "unconfirmed", "another_contact")
#: How a forgetting ended. ``complete``: nothing is left. ``unconfirmed``: something may be.
#: ``incomplete``: something is.
FORGET_STATES = ("complete", "incomplete", "unconfirmed")


@dataclass(frozen=True)
class Unremoved:
    """One thing that was not removed. ``error`` is the class of what the store raised, or ``""``."""

    part: str
    reason: str
    error: str = ""


@dataclass(frozen=True)
class Forgotten:
    """What :func:`forget_person` did. ``removed`` names the parts that held something and are gone;
    :data:`RECORD` when it is gone and what it held could not be read. Both lists empty: nothing was
    kept about that person. It is true (``if done:``) only when it is ``complete``."""

    tenant_id: str
    person_id: str = field(repr=False)
    removed: "Tuple[str, ...]"
    not_removed: "Tuple[Unremoved, ...]"

    @property
    def state(self) -> str:
        """One of :data:`FORGET_STATES`."""
        if not self.not_removed:
            return "complete"
        return "unconfirmed" if any(one.reason == "unconfirmed" for one in self.not_removed) else "incomplete"

    @property
    def complete(self) -> bool:
        """Is there nothing left? Only this one is an answer to "erase what you know about me"."""
        return self.state == "complete"

    def __bool__(self) -> bool:
        return self.complete


def _held(record: "Optional[ContactRecord]") -> "Tuple[str, ...]":
    """The parts of a record that hold something."""
    return tuple(name for name in FORGET_PARTS if getattr(record, name, None))


async def forget_person(access: ContactAccess, store: ContactRecordStore) -> Forgotten:
    """Remove everything this package keeps about the person, and say what happened.

    It deletes even when the record cannot be read first: one that is damaged must not be one that can
    never be forgotten. Then it reads again, because a store that raised nothing may have removed
    nothing. When the delete raised, a read that finds nothing proves nothing either: the answer is
    ``unconfirmed``, with the parts that were there before. A failure of the store is in the answer and
    is not raised. Call it again until ``complete``.

    The person's refusal to be learned from in groups goes with the rest: a host that must remember it
    keeps it elsewhere. A person with several ids (one per channel) is forgotten once for each."""
    access.require(FORGET)

    def said(removed: "Sequence[str]", *not_removed: Unremoved) -> Forgotten:
        return Forgotten(access.tenant_id, access.person_id, tuple(removed), not_removed)

    before, unread = await _asked(store.get, access)
    if before is not None and not access.owns(before):
        return said((), Unremoved(RECORD, "another_contact"))
    held = (RECORD,) if unread else _held(before)
    _, failed = await _asked(store.delete, access)
    after, unseen = await _asked(store.get, access)
    if unseen or (failed and after is None):
        return said((), *(Unremoved(part, "unconfirmed", failed or unseen) for part in held or (RECORD,)))
    if after is None:
        return said(held)
    if not access.owns(after):
        return said((), Unremoved(RECORD, "another_contact", failed))
    left = _held(after) or (RECORD,)
    reason = "delete_failed" if failed else "still_there"
    return said([part for part in held if part not in left and part != RECORD],
                *(Unremoved(part, reason, failed) for part in left))


__all__ = [
    "FORGET_PARTS",
    "FORGET_STATES",
    "RECORD",
    "UNREMOVED_REASONS",
    "ContactRecordStore",
    "ContactStoreError",
    "Forgotten",
    "InMemoryContactRecordStore",
    "ListLimits",
    "Reading",
    "RecordLimits",
    "Unremoved",
    "checked_record",
    "forget_person",
    "read_record",
    "write_record",
]
