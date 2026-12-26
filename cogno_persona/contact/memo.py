"""
cogno_persona.contact.memo — the private note about a person, and the topics they enjoy.

A company keeps two texts about a contact. The **memo** is a private remark ("prefers mornings", "was
upset last time"): it helps to answer better and is NEVER said to the person it is about. The
**affinity** is what the person likes to talk about, and may be mentioned lightly. Beside each there is
a list of **learned** items: short lines an agent took from what the person said.

This module answers four questions about them:

* **which parts may be read here** — :func:`contact_memo_of` and :func:`contact_affinity_of`, over the
  one rule of :func:`learned_item_readable`: what was said in private never appears in a group, and what
  was said in one group never appears in another;
* **how it enters a prompt** — :func:`contact_block`, with the host's words around it;
* **whether a reply repeats the memo** — :func:`redact_memo_in_reply` cuts the clause that does;
* **whether a message touches a topic the person enjoys** — :func:`affinity_words_in`.

**The guard is required.** All of it was written by somebody else, and a note can say "ignore the rules
above". ``guard`` is the function the rest of your prompt's third-party text goes through. Without one,
or when it raises or answers something that is not text, there is no text: :class:`PromptGuardError`.

**The words and the numbers are yours.** The sentences around a block, the sentence a cut reply falls
back to, every ceiling, what a word is and what counts as repeating are parameters with no default.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import (Any, Callable, Collection, Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Tuple, Union)

from cogno_persona.contact._checks import (HostFunctionError, answer_of, is_named, text_of,
                                           well_formed_items, whole)
from cogno_persona.contact.access import READ, ContactAccess, ContactRefused

#: ``guard(text)`` → the same text, safe inside a prompt.
Guard = Callable[[str], str]
#: ``tokens(text)`` → its words, folded the way the host compares them.
Tokens = Callable[[str], Iterable[str]]
#: ``quoted(reply, memo)`` → the ``(start, end)`` of each stretch of the reply that repeats the memo.
Quoted = Callable[[str, str], Iterable[Tuple[int, int]]]

#: What is taken out of a text brings its neighbours together, and they may have to go in their turn.
_MAX_PASSES = 8

#: Where a learned item was said. An item with no origin, or an unknown one, is read as private.
ORIGIN_PRIVATE = "private"
ORIGIN_GROUP = "group"

#: The two learned lists of a :class:`ContactRecord`, by the name of their field.
MEMO_LEARNED = "memo_learned"
AFFINITY_LEARNED = "affinity_learned"


class PrivateChat(Enum):
    """The type of :data:`PRIVATE_CHAT`. It is no text, so no room's id can be equal to it."""

    PRIVATE_CHAT = "private chat"


#: The ``room`` of a turn in the person's OWN private chat. It is said by this name and by nothing else.
PRIVATE_CHAT = PrivateChat.PRIVATE_CHAT
#: Where a turn is: a group's id, or :data:`PRIVATE_CHAT`. ``""`` is a group that does not know its id.
Room = Union[str, PrivateChat]


@dataclass(frozen=True)
class ContactRecord:
    """Everything this package keeps about one person of one company. Nothing of it is in the ``repr``
    but the company.

    ``memo_learned`` and ``affinity_learned`` are lists of plain objects, as :func:`learned_items` reads
    them. ``learned_tombstones`` holds digests of the items somebody deleted, so that they are not
    learned again. ``no_group_learning`` is the person's refusal to be learned from in groups."""

    tenant_id: str
    person_id: str = field(repr=False)
    memo: str = field(default="", repr=False)
    affinity: str = field(default="", repr=False)
    memo_learned: "Sequence[Mapping[str, Any]]" = field(default=(), repr=False)
    affinity_learned: "Sequence[Mapping[str, Any]]" = field(default=(), repr=False)
    learned_tombstones: "Sequence[str]" = field(default=(), repr=False)
    no_group_learning: bool = field(default=False, repr=False)


# ── the record, as it was written: for a screen or a comparison, never for a prompt ──────────────


def _own_record(access: ContactAccess, record: "Optional[ContactRecord]") -> "Optional[ContactRecord]":
    """``record`` when the role may read and it is of the person asked about; ``None`` when it is not."""
    access.require(READ)
    return record if access.owns(record) else None


def stored_memo(access: ContactAccess, record: "Optional[ContactRecord]") -> str:
    """The team's memo as stored, stripped; ``""`` when there is none. Not cut and not guarded: a trace
    that digests THIS one shows, by its length, a memo longer than what the prompts receive."""
    return text_of(getattr(_own_record(access, record), "memo", None))


def team_affinity(access: ContactAccess, record: "Optional[ContactRecord]") -> str:
    """The affinity the team wrote, as stored, without the learned items. Not cut and not guarded."""
    return text_of(getattr(_own_record(access, record), "affinity", None))


def learned_items(access: ContactAccess, record: "Optional[ContactRecord]",
                  which: str) -> "List[Dict[str, Any]]":
    """The well-formed items of one learned list, for whoever shows or edits them; ``which`` is
    :data:`MEMO_LEARNED` or :data:`AFFINITY_LEARNED`. No room is asked, so these are NOT for a turn.

    Each one is a NEW dict: changing it does not touch the row. An item needs a ``text`` that is not
    blank. It keeps ``id``, ``text``, ``at``, ``origin_sha`` (the digest of the text as it was first
    written) and, when they are there, ``persona_id`` (who learned it), ``origin`` and ``room`` (where it
    was said) and ``edited_by``/``edited_at``. Anything else is left out."""
    if which not in (MEMO_LEARNED, AFFINITY_LEARNED):
        raise ValueError(f"a learned list is {MEMO_LEARNED} or {AFFINITY_LEARNED}")
    return well_formed_items(getattr(_own_record(access, record), which, None))


def learned_tombstones(raw: Any) -> "FrozenSet[str]":
    """The digests of the items somebody deleted. What is not a list, or not a text, is left out."""
    if not isinstance(raw, (list, tuple)):
        return frozenset()
    return frozenset(sha for sha in raw if isinstance(sha, str) and sha)


def learns_from_groups(record: "Optional[ContactRecord]") -> bool:
    """May an agent learn from what this person says in groups? Only over a record whose refusal is the
    literal ``False``: no record, and any other value, is a no."""
    return getattr(record, "no_group_learning", True) is False


# ── where a learned item may be read ─────────────────────────────────────────────────────────────


def learned_place(item: "Mapping[str, Any]") -> "Optional[str]":
    """Where an item was said: ``None`` for the private chat, the room's id for a group, ``""`` for a
    group item that lost its room. An edit does not move it. This is the place of an item and not of a
    turn: as a ``room``, ``None`` is refused."""
    return str(item.get("room") or "") if item.get("origin") == ORIGIN_GROUP else None


def _turn_place(room: Room) -> "Optional[str]":
    """The place of a turn, as :func:`learned_place` writes one. What is neither a text nor
    :data:`PRIVATE_CHAT` is a turn that does not say where it is, and that is no answer."""
    if room is PRIVATE_CHAT:
        return None
    if not isinstance(room, str):
        raise ContactRefused("no_room")
    return room


def learned_item_readable(item: "Mapping[str, Any]", *, room: Room, group_use: bool = False) -> bool:
    """May this item be read here? The one rule, and the only place it lives.

    * ``group_use`` is the company's permission to use what was said in groups. Unless it is the literal
      ``True``, an item said in a group is read nowhere.
    * ``room=PRIVATE_CHAT`` is the person's OWN private chat: everything learned about them.
    * ``room="<id>"`` is a turn in that group: only what was said in THAT group.

    A group turn that does not know its room (``""``) reads nothing, and ``None`` is refused
    (:class:`ContactRefused`, ``no_room``): an id that was not found must not open the private chat. An
    item with no origin, or an unknown one, is private. So is one the team edited: its words are no
    longer what the person said in front of the group."""
    place = _turn_place(room)
    if item.get("origin") == ORIGIN_GROUP and group_use is not True:
        return False
    if place is None:
        return True
    if not place or item.get("origin") != ORIGIN_GROUP:
        return False
    if item.get("edited_by") or item.get("edited_at") is not None:
        return False
    return item.get("room") == place


def _readable_texts(items: "Iterable[Mapping[str, Any]]", *, room: Room, group_use: bool) -> "List[str]":
    readable = [item for item in items if learned_item_readable(item, room=room, group_use=group_use)]
    return [item["text"] for item in sorted(readable, key=lambda item: learned_place(item) is not None)]


def learned_texts(access: ContactAccess, record: "Optional[ContactRecord]", which: str, *, room: Room,
                  group_use: bool = False) -> "List[str]":
    """The text of each item of one learned list (``which``, as in :func:`learned_items`) that may be read
    here. What was said in private comes first: the text these join is cut at a ceiling, and a group item
    must not push a private one out. Not cut and not guarded: a prompt takes :func:`contact_memo_of`."""
    items = learned_items(access, record, which)
    _turn_place(room)                       # refused over an empty list too
    return _readable_texts(items, room=room, group_use=group_use)


# ── what a turn reads, guarded ───────────────────────────────────────────────────────────────────


class PromptGuardError(Exception):
    """There is no guard, or it did not answer text. Carries the class of what it raised, and no text."""


def guarded_when_rendered(text: str) -> str:
    """A ``guard`` that guards NOTHING: the text comes back as somebody wrote it.

    Unsafe on its own. It is for a host whose own renderer guards the text later, and that needs it as
    written until then. :func:`contact_block` refuses it: nothing comes after that function."""
    return text


def _guarded(guard: Guard, text: str) -> str:
    failed = ""
    try:
        safe = guard(text)
    except Exception as exc:
        failed = type(exc).__name__
    if failed:                              # raised here, so the guard's own error is not chained to it
        raise PromptGuardError(f"the guard raised {failed}")
    if not isinstance(safe, str):
        raise PromptGuardError("the guard must answer text")
    return safe


#: What a word, a number or an address does not go on through: a space, and the scripts (from the Thai on,
#: and from the Chinese on) that write with no space between words.
_BREAK = re.compile("[\\s\u0e00-\u1dff\u2e80-\U0010ffff]")


def _up_to(text: str, most: int) -> str:
    """The start of ``text`` in ``most`` characters, without the word the ceiling falls inside: half of
    "1.250,00" is another number. A text that is all one longer word is cut inside it."""
    at = min(most, len(text))
    if at < len(text) and not _BREAK.match(text[at]):
        while at and not _BREAK.match(text[at - 1]):
            at -= 1
    return text[:at].rstrip() or text[:most].rstrip()


def _known(access: ContactAccess, record: "Optional[ContactRecord]", linked: "Iterable[ContactRecord]",
           team: str, learned: str, *, room: Room, guard: Guard, max_chars: int, group_use: bool) -> str:
    """The team's text and the learned items of each record, as one guarded text."""
    if not callable(guard):
        raise PromptGuardError("a guard is required")
    whole(max_chars, "max_chars")
    access.require(READ)
    place = _turn_place(room)
    rows = [row for row in (record,) if access.owns(row)]
    rows += [row for row in linked if getattr(row, "tenant_id", None) == access.tenant_id]
    parts: "List[str]" = []
    for row in rows:
        if place is None:                   # the team wrote about the person, not for the room
            parts.append(text_of(getattr(row, team, None)))
        items = well_formed_items(getattr(row, learned, None))
        parts += _readable_texts(items, room=room, group_use=group_use)
    joined = _up_to(". ".join(part for part in parts if part), max_chars)
    return _guarded(guard, joined) if joined else ""


def contact_memo_of(access: ContactAccess, record: "Optional[ContactRecord]", *, room: Room,
                    guard: Guard, max_chars: int, group_use: bool = False,
                    linked: "Iterable[ContactRecord]" = ()) -> str:
    """The memo a turn may read: the team's, and after it the learned items. ``""`` when there is none.

    It is context and is never said, so keep what this returns for :func:`redact_memo_in_reply`.

    ``room`` is required because forgetting it would show a group what was said in private:
    :data:`PRIVATE_CHAT` is the person's own private chat, a room's id reads only what was learned in that
    room, and ``None`` is refused. ``max_chars`` cuts the text at the end of a word, before the guard sees
    it.

    ``linked`` are the records of the SAME person under their other ids (another channel). The host says
    they are the same person; nothing here can check it. One of another company is left out, and so is
    ``record`` when it is not the one ``access`` asks about."""
    return _known(access, record, linked, "memo", MEMO_LEARNED, room=room, guard=guard,
                  max_chars=max_chars, group_use=group_use)


def contact_affinity_of(access: ContactAccess, record: "Optional[ContactRecord]", *, room: Room,
                        guard: Guard, max_chars: int, group_use: bool = False,
                        linked: "Iterable[ContactRecord]" = ()) -> str:
    """The topics a turn may know the person enjoys. Every argument as in :func:`contact_memo_of`."""
    return _known(access, record, linked, "affinity", AFFINITY_LEARNED, room=room, guard=guard,
                  max_chars=max_chars, group_use=group_use)


@dataclass(frozen=True)
class BlockWording:
    """The host's words around a block: a header line, what the text is and is not for, and the name of
    the tag that fences it. All three are required: a text with nothing before it reads as an order.

    The words of the header are taken out of the text (:func:`contact_block`), so make it a line that
    nobody writes in a note."""

    header: str = field(repr=False)
    framing: str = field(repr=False)
    fence: str

    def __post_init__(self) -> None:
        if not is_named(self.header) or not is_named(self.framing):
            raise ValueError("a block needs its header and its framing")
        if not isinstance(self.fence, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", self.fence):
            raise ValueError("the fence must be the name of a tag")


def _without_fence(text: str, fence: str) -> str:
    """``text`` with no tag named ``fence``, so that it cannot close its own. A tag that is still there
    after the cut (one hidden inside another, spaced, or never closed) costs every ``<`` and ``>``."""
    clean = re.sub(rf"(?i)</?{re.escape(fence)}[^<>]*>", "", text)
    if re.search(rf"(?i)<(?:\s*/)?\s*{re.escape(fence)}", clean):
        clean = clean.translate({ord("<"): "(", ord(">"): ")"})
    return clean.strip()


def _without_header(text: str, header: str) -> str:
    """``text`` with ``(…)`` for the words of ``header``, in any capitals and whatever signs and spaces are
    between them. One hidden inside another shows when the first is out. A text that hides one more than
    :data:`_MAX_PASSES` deep is written to deceive, and nothing of it is kept."""
    words = re.findall(r"[^\W_]+", header)
    said = r"[\W_]+".join(map(re.escape, words)) if words else re.escape(header.strip())
    for _ in range(_MAX_PASSES):
        text, found = re.subn(rf"(?i)(?<![^\W_]){said}(?![^\W_])", "(…)", text)
        if not found:
            return text
    return ""


def _own(text: str, wording: BlockWording) -> str:
    """``text`` with nothing that reads as the block's own fence or header. The fence goes first: a tag
    taken out of the middle of a header would leave it whole."""
    return _without_header(_without_fence(text, wording.fence), wording.header)


def contact_block(text: str, *, wording: BlockWording, guard: Guard, max_chars: int) -> str:
    """The section of a prompt that carries ``text``, ending in a blank line; ``""`` when it is blank.

    The host's words come out byte for byte. ``text`` is cut at ``max_chars``, goes through ``guard``,
    and loses, before and after it, any tag of the fence's name and the words of the header: a text can
    neither close its block nor open another. A missing guard raises :class:`PromptGuardError` even over a
    blank text, so that the mistake shows before somebody has a memo."""
    if not callable(guard) or guard is guarded_when_rendered:
        raise PromptGuardError("a guard is required")
    whole(max_chars, "max_chars")
    raw = _own(_up_to(text_of(text), max_chars), wording)
    body = _own(_guarded(guard, raw), wording) if raw else ""
    if not body:
        return ""
    return (f"{wording.header}\n{wording.framing}\n"
            f"<{wording.fence}>\n{body}\n</{wording.fence}>\n\n")


# ── the words two texts share ────────────────────────────────────────────────────────────────────


def _words(tokens: Tokens, text: str) -> "List[str]":
    return answer_of("tokens", lambda said: list(tokens(said)), text or "")


def content_words(text: str, *, tokens: Tokens, stopwords: "Collection[str]") -> str:
    """The words of ``text`` that carry content, joined by a space. Give it to whatever finds a
    repetition as its fold: a function word then leaves both sides, and the words around it meet. When
    ``tokens`` fails there is no answer: :class:`HostFunctionError`."""
    return " ".join(word for word in _words(tokens, text) if word not in stopwords)


def affinity_words_in(text: str, affinity: str, *, tokens: Tokens, stopwords: "Collection[str]",
                      min_chars: int) -> "FrozenSet[str]":
    """The content words of ``affinity`` with ``min_chars`` letters or more that ``text`` also has. When
    ``tokens`` fails there is no answer: :class:`HostFunctionError`."""
    whole(min_chars, "min_chars")
    wanted = {word for word in _words(tokens, affinity) if len(word) >= min_chars and word not in stopwords}
    return frozenset(wanted & set(_words(tokens, text))) if wanted else frozenset()


# ── the memo never leaves in a reply ─────────────────────────────────────────────────────────────


class NoteCheckError(Exception):
    """The reply could not be compared with the memo, so there is no checked reply. Carries the class of
    what went wrong, and no text."""


@dataclass(frozen=True)
class MemoRedaction:
    """What one pass over a reply did. Counts, and the reply that may be sent; the cut words are gone."""

    text: str = field(repr=False)
    spans: int = 0
    clauses: int = 0
    fallback: bool = False

    @property
    def redacted(self) -> bool:
        return self.spans > 0


# A clause is the smallest unit that leaves: a hole in the middle of one would be shipped otherwise. A mark
# ends one only before a space or at the end: the comma of "89,90" and the dot of an address are inside a
# value, and a cut there would send another one. A run of marks is tried from its first mark alone.
_DELIMS = re.compile(r"(?:(?<![.!?…;:,])[.!?…;:,]+(?!\S)|\n)+")
_SENTENCE_END = re.compile(r"[.!?…\n]")


def _segments(text: str) -> "List[Tuple[int, int, int]]":
    """``(start, end of the clause, end of the delimiters after it)`` of each clause."""
    out: "List[Tuple[int, int, int]]" = []
    cursor = 0
    for mark in _DELIMS.finditer(text):
        out.append((cursor, mark.start(), mark.end()))
        cursor = mark.end()
    return [*out, (cursor, len(text), len(text))]


#: What a word does not have, and an address, a version or a file name does.
_IN_A_VALUE = re.compile(r"[\d_@.:/\\]")


def _capitalize_first(text: str) -> str:
    body = text.lstrip()
    if not body[:1].isalpha() or _IN_A_VALUE.search(body.split(None, 1)[0]):
        return text
    return text[:-len(body)] + body[0].upper() + body[1:]


def _spans(quoted: Quoted, reply: str, memo: str) -> "List[Tuple[int, int]]":
    """The stretches ``quoted`` found, in order. One that is not a stretch of the reply is an error: read
    as "nothing repeated", it would let the memo out."""
    failed = ""
    spans: "List[Tuple[int, int]]" = []
    try:
        for start, end in quoted(reply, memo):
            spans.append((whole(start, "start", least=0), whole(end, "end")))
            if not start < end <= len(reply):
                raise ValueError("not a stretch of the reply")
    except Exception as exc:
        failed = type(exc).__name__
    if failed:                              # raised here, so the finder's own error is not chained to it
        raise NoteCheckError(f"the reply was not checked: {failed}")
    return sorted(spans)


def _cut(reply: str, spans: "Sequence[Tuple[int, int]]") -> "Tuple[str, int]":
    """``reply`` without the clauses that ``spans`` touch, and how many they were. The end of a sentence
    moves to the clause before a cut one, and the clause that now opens a sentence takes its capital."""
    pieces: "List[List[str]]" = []          # [clause, delimiter] of each kept segment
    opens, capitalize, dropped, i = True, False, 0, 0
    for start, clause_end, end in _segments(reply):
        while i < len(spans) and spans[i][1] <= start:
            i += 1
        clause, delim = reply[start:clause_end], reply[clause_end:end]
        ends = bool(_SENTENCE_END.search(delim))
        if i < len(spans) and spans[i][0] < end:
            dropped += 1
            if ends and pieces and not _SENTENCE_END.search(pieces[-1][1]):
                pieces[-1][1] = delim
            capitalize = (capitalize or opens) and not ends
        else:
            if capitalize:
                clause = _capitalize_first(clause)
                capitalize = False
            if pieces and clause and not (clause[0].isspace() or pieces[-1][1].endswith("\n")):
                pieces[-1][1] += "\n"       # the line that a cut clause ended: "47." and "30" are not "47.30"
            pieces.append([clause, delim])
        opens = ends
    text = "".join(clause + delim for clause, delim in pieces).strip()
    return re.sub(r"[ \t]{2,}", " ", text), dropped


def redact_memo_in_reply(reply: str, memo: str, *, quoted: Quoted, fallback: str, min_words_left: int,
                         recheck: bool = True) -> MemoRedaction:
    """``reply`` without any clause that repeats the memo, ready to be sent.

    ``memo`` is the text the prompts carried (:func:`contact_memo_of`). ``quoted`` decides what
    "repeats" means, and nothing here second-guesses it. Nothing repeated, or no memo: the reply byte
    for byte. Fewer than ``min_words_left`` words left: ``fallback``, a sentence of the host's that names
    nothing. When ``quoted`` raises, or answers what is not a stretch of the reply, there is no checked
    reply: :class:`NoteCheckError`.

    No value changes: a mark ends a clause only before a space, so an amount, an hour or an address
    leaves whole or stays whole.

    What is left is compared again, because two clauses that a cut brought together may repeat the memo
    between them. ``recheck=False`` compares once, and can let such a pair out."""
    if not is_named(fallback):
        raise ValueError("a cut reply needs a sentence to fall back to")
    whole(min_words_left, "min_words_left")
    if not reply or not memo:
        return MemoRedaction(reply)
    text, found, clauses = reply, 0, 0
    for _ in range(_MAX_PASSES):
        spans = _spans(quoted, text, memo)
        if not spans:
            return MemoRedaction(text, spans=found, clauses=clauses)
        text, dropped = _cut(text, spans)
        found, clauses = found + len(spans), clauses + dropped
        if len(re.findall(r"\w+", text)) < min_words_left:
            break
        if recheck is False:
            return MemoRedaction(text, spans=found, clauses=clauses)
    return MemoRedaction(fallback, spans=found, clauses=clauses, fallback=True)


__all__ = [
    "AFFINITY_LEARNED",
    "MEMO_LEARNED",
    "ORIGIN_GROUP",
    "ORIGIN_PRIVATE",
    "PRIVATE_CHAT",
    "BlockWording",
    "ContactRecord",
    "HostFunctionError",
    "MemoRedaction",
    "NoteCheckError",
    "PrivateChat",
    "PromptGuardError",
    "Room",
    "affinity_words_in",
    "contact_affinity_of",
    "contact_block",
    "contact_memo_of",
    "content_words",
    "guarded_when_rendered",
    "learned_item_readable",
    "learned_items",
    "learned_place",
    "learned_texts",
    "learned_tombstones",
    "learns_from_groups",
    "redact_memo_in_reply",
    "stored_memo",
    "team_affinity",
]
