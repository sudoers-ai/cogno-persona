"""
cogno_persona.contact.access — whose data a call is about, and who is asking.

What a company keeps about a person is personal data, so whatever reads, writes or forgets a stored record
starts with three things: the company, the person, and a role the host allows. They travel together as one
:class:`ContactAccess`, which none of these functions has a default for.

A function of this package that takes none hands out no text of a record. It answers a yes or no, a place
or digests about what its caller already holds (``learned_item_readable``, ``learned_place``,
``learned_tombstones``, ``learns_from_groups``, ``checked_record``), or it works on days, or on a text that
one of the others had answered (``contact_block``, ``redact_memo_in_reply``).

**Every doubt is a refusal.** An empty company or person is nobody, never "all of them". A role check
that is missing, that raises, or that answers anything other than the literal ``True`` refuses. A row
that says it is of somebody else is treated as no row.

A refusal is a :class:`ContactRefused` with a ``reason`` out of :data:`REFUSALS`. It is never an empty
answer: "you may not read this" and "there is nothing to read" are different facts. It names no id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from cogno_persona.contact._checks import is_named

#: What a role may be allowed to do with what is kept about a person.
READ = "read"
WRITE = "write"
FORGET = "forget"
ACTIONS = (READ, WRITE, FORGET)

#: Every reason a call is refused. ``role_check_failed``: the host's check raised. ``another_contact``:
#: the data handed in is of another person or company. ``not_a_contact``: the id is not a person's.
#: ``no_room``: the call does not say in which room, or in the private chat, the text will be read.
REFUSALS = ("no_company", "no_person", "role_refused", "role_check_failed", "another_contact",
            "not_a_contact", "no_room")


class ContactRefused(Exception):
    """A call about a person that was refused. ``reason`` is one of :data:`REFUSALS`."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class ContactAccess:
    """One role asking about ONE person of ONE company.

    ``allows(role, action)`` is the host's rule, with ``action`` out of :data:`ACTIONS`; only the literal
    ``True`` is a yes. It is asked again on every call, so a role that loses its access loses it at
    once. The ids are compared as they are, with no folding. The person's id stays out of the ``repr``:
    on some channels it is a telephone number."""

    tenant_id: str
    person_id: str = field(repr=False)
    role: str
    allows: "Callable[[str, str], bool]" = field(repr=False)

    def __post_init__(self) -> None:
        if not is_named(self.tenant_id):
            raise ContactRefused("no_company")
        if not is_named(self.person_id):
            raise ContactRefused("no_person")

    def require(self, action: str) -> None:
        """Return when the role may do ``action``; raise :class:`ContactRefused` in every other case."""
        if action not in ACTIONS or not is_named(self.role):
            raise ContactRefused("role_refused")
        failed = False
        try:
            answer = self.allows(self.role, action)
        except Exception:
            failed = True
        if failed:                          # raised here, so the check's own error is not chained to it
            raise ContactRefused("role_check_failed")
        if answer is not True:
            raise ContactRefused("role_refused")

    def owns(self, row: Any) -> bool:
        """Does ``row`` say it is of this person, in this company?"""
        return ((getattr(row, "tenant_id", None), getattr(row, "person_id", None))
                == (self.tenant_id, self.person_id))


__all__ = [
    "ACTIONS",
    "FORGET",
    "READ",
    "REFUSALS",
    "WRITE",
    "ContactAccess",
    "ContactRefused",
]
