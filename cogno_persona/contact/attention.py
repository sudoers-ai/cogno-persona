"""
cogno_persona.contact.attention — the rhythm of a relationship, not its size.

What a contact consumes says how much. This module says how often they come, and whether they come back:

    "has not written for 34 days, and used to write every 3"

which is ``days_since_last=34`` beside ``median_gap_days=3``: a cadence that collapsed, and something a
person can act on.

**The unit is the DAY.** Two messages an hour apart are one appearance; so are forty in an afternoon. The
timezone the days are read in is the caller's: near midnight it decides which day an appearance falls on.

**Coming back, defined:**

* a **gap** is the distance between two consecutive days on which the contact appeared;
* a gap of ``silence_days`` or more is a **silence**;
* a **re-engagement** is an appearance that ENDS a silence.

So the first appearance is never one, two appearances on the day of a return are one return, and the
silence the contact is in RIGHT NOW is not one: they have not come back yet. That one is
``days_since_last``.

``silence_days`` has no default and travels with the count it produced, beside ``median_gap_days`` and
``longest_silence_days``: they show whether such a gap is even unusual for this contact.

Dates in, numbers out. ``today`` is a parameter: a profile that moved with the wall clock could not be
checked at its boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Iterable, List, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from cogno_persona.contact._checks import whole
from cogno_persona.contact.access import READ, ContactAccess, ContactRefused


@dataclass(frozen=True)
class AttentionProfile:
    """Rhythm and return. A contact with no activity has zero appearances, which is an answer and not a
    failure."""

    active_days: int                       # distinct days the contact appeared
    first_day: Optional[date]
    last_day: Optional[date]
    days_since_last: Optional[int]         # None only when the contact never appeared
    median_gap_days: Optional[float]       # None with fewer than two appearances
    longest_silence_days: Optional[int]
    reengagements: int                     # silences BROKEN, never the current one
    silence_days: int                      # the cut that produced `reengagements`

    @property
    def has_activity(self) -> bool:
        return self.active_days > 0


def gaps_between(days: "Sequence[date]") -> "List[int]":
    """Days between consecutive appearances, in the order given; empty for fewer than two. Public because
    it is the whole definition in one line, for whoever checks a surprising number."""
    return [(later - earlier).days for earlier, later in zip(days, days[1:])]


def _median(values: "Sequence[int]") -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    return float(ordered[half]) if len(ordered) % 2 else (ordered[half - 1] + ordered[half]) / 2.0


def _day(value: Any, name: str) -> date:
    """``value`` when it is a date. An instant is refused: two of one day would count as two days."""
    if type(value) is not date:
        raise ValueError(f"{name} must be a date, not an instant")
    return value


def compute_attention(active_days: "Iterable[date]", *, today: date, silence_days: int) -> AttentionProfile:
    """The rhythm of one contact, from the days they appeared. Repeated and unordered days are fine; a
    day after ``today`` (a clock that was wrong) never makes a negative silence."""
    whole(silence_days, "silence_days")
    _day(today, "today")
    days = sorted({_day(day, "active_days") for day in active_days})
    gaps = gaps_between(days)
    return AttentionProfile(
        active_days=len(days),
        first_day=days[0] if days else None,
        last_day=days[-1] if days else None,
        days_since_last=max(0, (today - days[-1]).days) if days else None,
        median_gap_days=_median(gaps) if gaps else None,
        longest_silence_days=max(gaps) if gaps else None,
        reengagements=sum(1 for gap in gaps if gap >= silence_days),
        silence_days=silence_days,
    )


# ── the answer for a screen ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ContactActivity:
    """What a meter knows of one contact: the days they appeared, and in how many sessions."""

    tenant_id: str
    person_id: str = field(repr=False)
    active_days: "Sequence[date]"
    sessions: int


class AttentionProfileOut(BaseModel):
    """A closed response: rhythm first, and the sessions as context."""

    model_config = ConfigDict(extra="forbid")

    identity_id: str = Field(repr=False)
    #: ``False``: the contact is only in the meter, and no directory row was found for them.
    registered: bool
    #: Distinct days the contact appeared: the denominator that makes the rhythm readable.
    active_days: int
    first_day: Optional[str] = None
    last_day: Optional[str] = None
    #: The number to act on today. ``None`` only when the contact never appeared.
    days_since_last: Optional[int] = None
    #: The other half of the sentence: "and used to write every 3 days".
    median_gap_days: Optional[float] = None
    longest_silence_days: Optional[int] = None
    #: Silences BROKEN, never the one the contact may be in right now, and the cut that produced them.
    reengagements_after_silence: int
    silence_days: int
    sessions: int
    avg_appearances_per_session: Optional[float] = None
    #: The ids that are never answered about, in the host's own words.
    excludes: List[str]


def build_attention_profile(access: ContactAccess, activity: ContactActivity, *, today: date,
                            silence_days: int, registered: bool, excludes: "Iterable[str]",
                            is_excluded: "Callable[[str], bool]") -> AttentionProfileOut:
    """The response about the person ``access`` asks about.

    An ``activity`` of somebody else is refused (:class:`ContactRefused`, ``another_contact``). A meter
    also counts under ids that are no person's (a service, an administrator's own use):
    ``is_excluded(person_id)`` says which, and only the literal ``False`` lets an id through
    (``not_a_contact``). ``excludes`` is how the host writes that rule on the response."""
    access.require(READ)
    if not access.owns(activity):
        raise ContactRefused("another_contact")
    try:
        excluded = is_excluded(access.person_id)
    except Exception:
        excluded = True
    if excluded is not False:
        raise ContactRefused("not_a_contact")
    sessions = whole(activity.sessions, "sessions", least=0)
    rhythm = compute_attention(activity.active_days, today=today, silence_days=silence_days)
    return AttentionProfileOut(
        identity_id=access.person_id,
        registered=registered is True,
        active_days=rhythm.active_days,
        first_day=rhythm.first_day.isoformat() if rhythm.first_day else None,
        last_day=rhythm.last_day.isoformat() if rhythm.last_day else None,
        days_since_last=rhythm.days_since_last,
        median_gap_days=rhythm.median_gap_days,
        longest_silence_days=rhythm.longest_silence_days,
        reengagements_after_silence=rhythm.reengagements,
        silence_days=rhythm.silence_days,
        sessions=sessions,
        # A session can cross midnight, so more days than sessions is normal.
        avg_appearances_per_session=round(rhythm.active_days / sessions, 2) if sessions else None,
        excludes=list(excludes),
    )


__all__ = [
    "AttentionProfile",
    "AttentionProfileOut",
    "ContactActivity",
    "build_attention_profile",
    "compute_attention",
    "gaps_between",
]
