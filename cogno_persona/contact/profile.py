"""
cogno_persona.contact.profile — how a person WRITES, as closed values computed from their own messages.

No model, and no word of theirs in the answer. Given the messages one person wrote (the text, the
instant, was it audio, was it in a group), :func:`profile_of` returns a :class:`ContactProfile`: one
value per field out of a closed vocabulary, or ``None``. :func:`suggest_trait` returns the ONE voice
trait those messages suggest, or ``""``. Both are returned values: nothing is stored or applied here, and
a trait is only ever set by somebody who accepts it.

**What a value means.** Each message gets one label per field, and a field takes the label that MORE THAN
HALF of its sample carries. A sample smaller than ``min_messages``, or no such label, is ``None``: not
measured, never a guess. So the same messages give the same values in any order, and there is no tie.

**What each sample is.** Size, formality, tone and the way of asking read only what was TYPED: the length
and the punctuation of a transcript are the transcriber's. The way of asking reads only the messages that
ask for something. The period of the day needs the instant, in the CONTACT's own timezone.

**What it never says.** Nothing about health, mood, personality or any subject. The fields describe the
form of the messages.

**Whose messages.** A profile mixes nobody: each message says whose it is, and one of another person, or
of another company, is not counted. The numbers, the marks of a language (:class:`Marks`; this module
ships :data:`PORTUGUESE_MARKS`), the fold and the table of traits arrive as :class:`ProfileRules`.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Pattern, Sequence, Tuple

from cogno_persona.contact._checks import HostFunctionError, answer_of, is_named, whole
from cogno_persona.contact.access import READ, ContactAccess


class Size(str, Enum):
    """How long the person's typed messages usually are."""
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


class Formality(str, Enum):
    """The register they write in (``neutral``: no mark of either, or one of each)."""
    FORMAL = "formal"
    CASUAL = "casual"
    NEUTRAL = "neutral"


class Tone(str, Enum):
    """The usual tone of the words (``neutral``: no mark of either). Never a mood."""
    WARM = "warm"
    HUMOROUS = "humorous"
    NEUTRAL = "neutral"


class Asking(str, Enum):
    """Do they ask straight away, or explain first?"""
    DIRECT = "direct"
    CONTEXT = "context"


class Period(str, Enum):
    """The part of the contact's day: 0-6h, 6-12h, 12-18h, 18-24h."""
    DAWN = "dawn"
    MORNING = "morning"
    AFTERNOON = "afternoon"
    EVENING = "evening"


class Medium(str, Enum):
    """Typed or spoken."""
    TEXT = "text"
    AUDIO = "audio"


class GroupRole(str, Enum):
    """What they do in groups: ask, answer somebody, start a subject, or only read."""
    ASKS = "asks"
    ANSWERS = "answers"
    STARTS = "starts"
    READS = "reads"


@dataclass(frozen=True)
class WrittenMessage:
    """One message a person wrote. ``at`` is epoch seconds. ``is_reply`` is whether it answered somebody
    else's message, ``None`` when that was not kept: such a group message counts in the sample and is
    neither an answer nor a new subject. The words stay out of the ``repr``."""

    tenant_id: str
    person_id: str = field(repr=False)
    text: str = field(repr=False)
    at: Optional[float] = None
    audio: bool = False
    group: bool = False
    is_reply: Optional[bool] = None


@dataclass(frozen=True)
class ContactProfile:
    """One closed value per field; ``None`` is "not measured"."""

    size: Optional[Size] = None
    formality: Optional[Formality] = None
    tone: Optional[Tone] = None
    asking: Optional[Asking] = None
    period: Optional[Period] = None
    medium: Optional[Medium] = None
    group_role: Optional[GroupRole] = None


# ── the marks of a language ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Marks:
    """The marks of one language, as patterns over FOLDED text. ``greeting`` is taken out before the way
    of asking is read (a "good morning" is not context); ``request`` is where the asking starts."""

    formal: "Pattern[str]"
    casual: "Pattern[str]"
    humorous: "Pattern[str]"
    warm: "Pattern[str]"
    greeting: "Pattern[str]"
    request: "Pattern[str]"


#: Brazilian Portuguese, over text in lower case and with no accents.
PORTUGUESE_MARKS = Marks(
    formal=re.compile(
        r"\b(?:senhor(?:a|es|as)?|sr|sra|prezad[oa]s?|cordialmente|atenciosamente|por gentileza|"
        r"gostaria|poderia|solicito|agradeco|informo)\b"),
    casual=re.compile(
        r"\b(?:vcs?|tbm?|blz|vlw|flw|pq|mano|bora|ta|to|pra|pro|ne|eai|e ai|beleza|valeu|falou|"
        r"show|top|k{2,}|(?:rs){2,})\b"),
    humorous=re.compile(r"\b(?:k{3,}|(?:ha){2,}h?|(?:he){2,}h?|(?:rs){2,})\b|[😂🤣😆😹]"),
    warm=re.compile(
        r"\b(?:obrigad[oa]|brigad[oa]|agradeco|bom dia|boa tarde|boa noite|querid[oa]s?|abracos?|"
        r"beijos?|bjs?|adorei)\b|[❤💕🥰😍😊🤗🙏]"),
    greeting=re.compile(
        r"\b(?:oi+|ola|bom dia|boa tarde|boa noite|tudo (?:bem|bom)|e ai|como vai)\b\s*[,.!?]*"),
    request=re.compile(
        r"\b(?:quero|queria|preciso|precisava|gostaria|pode|poderia|consegue|manda|mande|envia|envie|"
        r"marca|marque|remarca|remarque|cancela|cancele|me (?:diz|diga|fala|fale|passa|passe|ajuda|"
        r"ajude))\b"),
)

#: The trait each value suggests, in the vocabulary of the voice traits. A value that is not here
#: suggests nothing: a middle, or an absence of marks, is not a preference. The ORDER settles two fields
#: with the same share.
TRAIT_OF: "Tuple[Tuple[Enum, str], ...]" = (
    (Size.SHORT, "concise"), (Size.LONG, "detailed"),
    (Asking.DIRECT, "direct"),
    (Formality.FORMAL, "formal"), (Formality.CASUAL, "casual"),
    (Tone.WARM, "warm"), (Tone.HUMOROUS, "humorous"),
)


@dataclass(frozen=True)
class ProfileRules:
    """The host's rules, none of them with a default.

    * ``min_messages``: a field is measured over at least this many messages of its own sample.
    * ``suggest_tenths``: the share of a sample, in tenths, that must agree before it suggests a trait.
    * ``short_max_words``, ``medium_max_words``: a typed message of up to this many words is short; up to
      the next, medium; above it, long.
    * ``context_min_words``: this many words before the request make it a request with context.
    * ``marks``, ``fold``: the language, and how its text is folded before the marks are looked for. A
      fold that fails is a :class:`HostFunctionError`.
    * ``traits``: the trait each value suggests, in order (:data:`TRAIT_OF`)."""

    min_messages: int
    suggest_tenths: int
    short_max_words: int
    medium_max_words: int
    context_min_words: int
    marks: Marks
    fold: "Callable[[str], str]" = field(repr=False)
    traits: "Sequence[Tuple[Enum, str]]"

    def __post_init__(self) -> None:
        for name in ("min_messages", "suggest_tenths", "short_max_words", "context_min_words"):
            whole(getattr(self, name), name)
        whole(self.medium_max_words, "medium_max_words", least=self.short_max_words + 1)
        if self.suggest_tenths > 10:
            raise ValueError("suggest_tenths must be 10 or less")
        if not all(isinstance(value, Enum) and is_named(trait) for value, trait in self.traits):
            raise ValueError("traits must pair a value of a field with the name of its trait")


_WORD = re.compile(r"\w+")
_SENTENCE = re.compile(r"[^.!?;\n]+[.!?;\n]*")


def _size(folded: str, rules: ProfileRules) -> Size:
    words = len(_WORD.findall(folded))
    if words <= rules.short_max_words:
        return Size.SHORT
    return Size.MEDIUM if words <= rules.medium_max_words else Size.LONG


def _formality(folded: str, marks: Marks) -> Formality:
    formal, casual = bool(marks.formal.search(folded)), bool(marks.casual.search(folded))
    if formal == casual:                       # no mark, or one of each
        return Formality.NEUTRAL
    return Formality.FORMAL if formal else Formality.CASUAL


def _tone(folded: str, marks: Marks) -> Tone:
    if marks.humorous.search(folded):
        return Tone.HUMOROUS
    return Tone.WARM if marks.warm.search(folded) else Tone.NEUTRAL


def _asking(folded: str, rules: ProfileRules) -> Optional[Asking]:
    """How this message asks, or ``None`` when it asks for nothing. The greeting is not context."""
    before = 0
    for sentence in _SENTENCE.findall(rules.marks.greeting.sub(" ", folded)):
        mark = rules.marks.request.search(sentence)
        if mark or ("?" in sentence and _WORD.search(sentence)):
            before += len(_WORD.findall(sentence[:mark.start()])) if mark else 0
            return Asking.CONTEXT if before >= rules.context_min_words else Asking.DIRECT
        before += len(_WORD.findall(sentence))
    return None


def _period(at: Any, tz: tzinfo) -> Optional[Period]:
    """The period of an instant, or ``None`` when ``at`` is not one (``nan``, or a year nobody lived)."""
    if isinstance(at, bool) or not isinstance(at, (int, float)):
        return None
    try:
        hour = datetime.fromtimestamp(at, tz).hour
    except (ValueError, OverflowError, OSError):
        return None
    return (Period.DAWN, Period.MORNING, Period.AFTERNOON, Period.EVENING)[hour // 6]


def _group_role(message: WrittenMessage) -> Optional[GroupRole]:
    if "?" in message.text:
        return GroupRole.ASKS
    if message.is_reply is None:
        return None
    return GroupRole.ANSWERS if message.is_reply else GroupRole.STARTS


# ── the rule: a sample, and the label most of it carries ─────────────────────────────────────────


def _labels(access: ContactAccess, messages: "Sequence[WrittenMessage]", rules: ProfileRules,
            tz: "Optional[tzinfo]" = None) -> "Dict[str, List[Any]]":
    """The label of each message, per field of :class:`ContactProfile`: each list is that field's sample.
    A message of somebody else, or with no text, counts nowhere; with no ``tz`` the period has no
    sample."""
    said = [m for m in messages if access.owns(m) and is_named(m.text)]
    typed = [answer_of("fold", rules.fold, m.text) for m in said if not m.audio]
    asking = [_asking(t, rules) for t in typed]
    period = [_period(m.at, tz) for m in said] if tz is not None else []
    return {
        "size": [_size(t, rules) for t in typed],
        "formality": [_formality(t, rules.marks) for t in typed],
        "tone": [_tone(t, rules.marks) for t in typed],
        "asking": [a for a in asking if a is not None],
        "period": [p for p in period if p is not None],
        "medium": [Medium.AUDIO if m.audio else Medium.TEXT for m in said],
        "group_role": [_group_role(m) for m in said if m.group],
    }


def _usual(labels: "List[Any]", rules: ProfileRules) -> Any:
    """The label more than half of the sample carries; ``None`` for a small sample, or for no such
    label."""
    if len(labels) < rules.min_messages:
        return None
    label, count = Counter(labels).most_common(1)[0]
    return label if 2 * count > len(labels) else None


def profile_of(access: ContactAccess, messages: "Sequence[WrittenMessage]", *, tz: tzinfo,
               rules: ProfileRules, room_messages: int = 0) -> ContactProfile:
    """The profile of the ONE person ``access`` asks about, out of the messages that are theirs.

    ``tz`` is the contact's timezone. The caller chooses the window and the places the messages come
    from. ``room_messages`` is how many messages OTHER people wrote, in the same window, in the groups
    this person is a member of. Silence is only ``reads`` when there was something to answer: a person
    with no group message is :attr:`GroupRole.READS` from ``min_messages`` of those on, and ``None`` when
    the caller does not know."""
    access.require(READ)
    whole(room_messages, "room_messages", least=0)
    labels = _labels(access, messages, rules, tz)
    values = {name: _usual(sample, rules) for name, sample in labels.items()}
    if not labels["group_role"] and room_messages >= rules.min_messages:
        values["group_role"] = GroupRole.READS
    return ContactProfile(**values)


def suggest_trait(access: ContactAccess, messages: "Sequence[WrittenMessage]", *,
                  rules: ProfileRules) -> str:
    """The ONE voice trait this person's messages suggest (``rules.traits``), or ``""``.

    A field suggests its trait when at least ``min_messages`` messages speak about it and
    ``suggest_tenths`` tenths of them carry the same value. The field with the largest share wins, and
    the order of the table settles an equal one."""
    access.require(READ)
    # By kind too: two fields have a "neutral", and as texts they are equal.
    traits = {(type(value), value): trait for value, trait in rules.traits}
    rank = [trait for _, trait in rules.traits]
    found: "List[Tuple[float, int, str]]" = []
    for sample in _labels(access, messages, rules).values():
        value = _usual(sample, rules)
        trait, count = traits.get((type(value), value)), sample.count(value)
        if trait and 10 * count >= rules.suggest_tenths * len(sample):
            found.append((-count / len(sample), rank.index(trait), trait))
    return min(found)[2] if found else ""


__all__ = [
    "PORTUGUESE_MARKS",
    "TRAIT_OF",
    "Asking",
    "ContactProfile",
    "Formality",
    "GroupRole",
    "HostFunctionError",
    "Marks",
    "Medium",
    "Period",
    "ProfileRules",
    "Size",
    "Tone",
    "WrittenMessage",
    "profile_of",
    "suggest_trait",
]
