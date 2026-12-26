"""
cogno_persona.flows.workflows — the chain of hand-offs a conversation follows, as data.

A workflow is a short linear chain: step 0 is a persona, step 1 another one, and the last step may be
a room where PEOPLE take over. It carries no logic. A host reads it to know who takes the
conversation next, and each step's ``handoff_prompt`` is text the company wrote: it goes into a
prompt only through the host's prompt guard.

**A company's chain, or a shared one.** A row belongs to one company, or to :data:`GLOBAL_SCOPE`, the
chains every company may use. A read looks at the company's own rows first and at the shared ones
after; it never looks at another company's. An empty company id is nobody's: it reads nothing, and a
write with it is refused.

**The room is the company's.** The last step of a shared chain cannot say which room takes over,
because a room belongs to one company. Each company chooses its own (:class:`WorkflowGroupStore`),
and :func:`step_group_ref` is the one place that answers "which room". When it cannot know, the
answer is no room.

**Nobody follows a chain by accident.** :func:`effective_workflow_id` answers the chain the contact
was given, or the company's base chain for the ``roles`` the host names, or ``""``.

:func:`validate_workflow` reads the shape alone, so it needs no catalogue: whether a persona exists,
or a room is one of the company's, is for the host to check. The stores do not validate on ``save``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, runtime_checkable
from uuid import uuid4

from cogno_persona.flows._ids import is_named

logger = logging.getLogger(__name__)

#: The key under ``identity.extra`` that says which workflow a contact follows. Absent or empty: none.
WORKFLOW_ID_KEY = "workflow_id"

#: The scope of a workflow every company may use. It fills the place of a company id, so a table that
#: keys its rows by company needs no null.
GLOBAL_SCOPE = "*"

#: How the id of a shared workflow starts. A company's own id must never start like this.
GLOBAL_ID_PREFIX = "g:"

#: What a step may be: another persona, or a room of people, which ends the chain.
STEP_KINDS: "Tuple[str, ...]" = ("human_group", "persona")

#: What a new visit does to a contact who stopped in the middle of the chain: ``restart`` forgets the
#: position, ``continue`` keeps it.
ON_NEW_VISIT_MODES: "Tuple[str, ...]" = ("restart", "continue")
DEFAULT_ON_NEW_VISIT = "continue"

#: Every reason :func:`validate_workflow` can answer. A screen switches on these codes.
WORKFLOW_REASONS: "Tuple[str, ...]" = (
    "too_few_steps",             # fewer than two: a chain needs a from and a to
    "malformed_step",            # a position that is not a whole number, or a field that is not text
    "positions_not_contiguous",  # not 0, 1, 2, … without a gap or a repeat
    "persona_repeats",           # the same persona in two steps in a row
    "human_group_not_last",      # a room of people anywhere but at the end
    "unknown_kind",              # outside STEP_KINDS
    "kind_field_mismatch",       # a persona step without its persona, a room step without its room
    "handoff_prompt_too_long",   # over the ceiling the caller gave
    "on_new_visit_invalid",      # outside ON_NEW_VISIT_MODES
    "max_handoffs_invalid",      # outside the bounds the caller gave
)


def is_global_workflow_id(workflow_id: Any) -> bool:
    """Does this id name a SHARED workflow? The one reader of :data:`GLOBAL_ID_PREFIX`: a door that
    edits a company's own rows asks here before it takes an id."""
    return isinstance(workflow_id, str) and workflow_id.startswith(GLOBAL_ID_PREFIX)


def mint_global_workflow_id() -> str:
    """A new id for a shared workflow. The server makes it; a client never names one."""
    return f"{GLOBAL_ID_PREFIX}{uuid4().hex}"


# ── whose workflow a contact follows ─────────────────────────────────────────────────────────────


def identity_workflow_id(identity: Any) -> "Optional[str]":
    """The workflow this contact was given, or ``None``. The one reader of
    ``extra[WORKFLOW_ID_KEY]``: absent, not text and blank are all "none"."""
    extra = getattr(identity, "extra", None)
    chosen = extra.get(WORKFLOW_ID_KEY) if isinstance(extra, dict) else None
    return (chosen.strip() or None) if isinstance(chosen, str) else None


def effective_is_own(identity: Any) -> bool:
    """Was the contact GIVEN a workflow, instead of entering by the company's base one? A host that
    lets a contact leave the base chain by asking for a persona by name may not allow it here."""
    return identity_workflow_id(identity) is not None


def plain_role(role: Any) -> str:
    """The role as it is written, trimmed and in capitals; ``""`` for anything that is not text."""
    return role.strip().upper() if isinstance(role, str) else ""


def effective_workflow_id(identity: Any, tenant: Any, *, roles: "Iterable[str]",
                          role_of: "Callable[[Any], str]" = plain_role) -> str:
    """The workflow a contact follows, the company's base one included; ``""`` when there is none.

    * The contact's own (:func:`identity_workflow_id`) wins, whatever the role: somebody chose it.
    * Otherwise ``tenant.base_workflow_id``, and only for a contact whose role is one of ``roles``:
      the people the company serves. Somebody who works there and writes to a persona is not a new
      customer, and is not put in the chain made for one.

    ``role_of`` reads the role. By default a role that is missing, blank or unknown is not in
    ``roles``, so that contact enters no chain. A host that already reads such a contact as a visitor
    passes the function that does it.
    """
    own = identity_workflow_id(identity)
    if own:
        return own
    welcome = {plain_role(r) for r in ((roles,) if isinstance(roles, str) else roles)} - {""}
    if role_of(getattr(identity, "role", "")) not in welcome:
        return ""
    base = getattr(tenant, "base_workflow_id", "")
    return base.strip() if isinstance(base, str) else ""


# ── the shape ────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Workflow:
    """The header of one chain; its steps are :class:`WorkflowStep` rows.

    ``back_allowed`` lets a conversation go back one step; off unless the company says so.
    ``max_handoffs`` is how many hand-offs one conversation may take, both directions counted, and is
    ONE unless given: a chain moves once. ``on_new_visit`` is one of :data:`ON_NEW_VISIT_MODES`."""

    tenant_id: str
    workflow_id: str
    name: str = field(default="", repr=False)
    back_allowed: bool = False
    max_handoffs: int = 1
    on_new_visit: str = DEFAULT_ON_NEW_VISIT
    created_at: "Optional[datetime]" = None
    updated_at: "Optional[datetime]" = None


@dataclass(frozen=True)
class WorkflowStep:
    """One step. ``position`` counts from 0 without a gap. A ``persona`` step carries a ``persona_id``
    and no ``group_ref``; a ``human_group`` step the reverse. ``handoff_prompt`` is the company's own
    text, so it stays out of the ``repr``."""

    tenant_id: str
    workflow_id: str
    position: int
    kind: str
    persona_id: str = ""
    group_ref: str = ""
    handoff_prompt: str = field(default="", repr=False)


def workflow_continues_on_new_visit(wf: Any) -> bool:
    """Does a new visit KEEP the contact's position in the chain? ``False`` only for the explicit
    ``restart``: a header that could not be read never makes a contact lose their place."""
    return str(getattr(wf, "on_new_visit", "") or "").strip().lower() != "restart"


def _is_whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _well_formed(step: Any) -> bool:
    texts = (step.kind, step.persona_id, step.group_ref, step.handoff_prompt)
    return _is_whole(step.position) and all(isinstance(text, str) for text in texts)


def _fields_match(step: Any) -> bool:
    """Does the step carry what its kind needs, and nothing of the other? A kind nobody knows has a
    reason of its own. An id made of spaces is not an id."""
    if step.kind == "persona":
        return is_named(step.persona_id) and not step.group_ref
    if step.kind == "human_group":
        return is_named(step.group_ref) and not step.persona_id
    return True


def _shape_reasons(steps: "Sequence[Any]", longest_prompt: int) -> "List[str]":
    """The reasons that compare steps with each other. Every step here is well formed."""
    reasons: "List[str]" = []
    if [s.position for s in steps] != list(range(len(steps))):
        reasons.append("positions_not_contiguous")
    ordered = sorted(steps, key=lambda s: s.position)
    if any(a.kind == b.kind == "persona" and a.persona_id == b.persona_id
           for a, b in zip(ordered, ordered[1:])):
        reasons.append("persona_repeats")
    if any(s.kind == "human_group" for s in ordered[:-1]):
        reasons.append("human_group_not_last")
    if any(s.kind not in STEP_KINDS for s in steps):
        reasons.append("unknown_kind")
    if not all(_fields_match(s) for s in steps):
        reasons.append("kind_field_mismatch")
    if any(len(s.handoff_prompt) > longest_prompt for s in steps):
        reasons.append("handoff_prompt_too_long")
    return reasons


def validate_workflow(wf: Any, steps: "Sequence[Any]", *, longest_prompt: int,
                      handoffs: "Optional[Tuple[int, int]]") -> "Tuple[str, ...]":
    """Everything wrong with a chain, as :data:`WORKFLOW_REASONS` codes; ``()`` when it is good.

    ``longest_prompt`` is how many characters of ``handoff_prompt`` you accept. ``handoffs`` is the fewest and
    the most hand-offs a chain may allow, both included; ``None`` says that YOU check
    ``max_handoffs``, and then a chain without a limit passes here. Both have to be said, and a bound
    that is not a whole number raises ``ValueError``: a ceiling nobody can compare is no ceiling."""
    if not _is_whole(longest_prompt) or longest_prompt < 0:
        raise ValueError("longest_prompt must be a whole number, 0 or more")
    if handoffs is not None and not (
            isinstance(handoffs, (tuple, list)) and len(handoffs) == 2
            and all(_is_whole(n) for n in handoffs) and 1 <= handoffs[0] <= handoffs[1]):
        raise ValueError("handoffs must be (fewest, most), whole numbers from 1 up")
    steps = list(steps)
    reasons: "List[str]" = ["too_few_steps"] if len(steps) < 2 else []
    if all(_well_formed(s) for s in steps):
        reasons += _shape_reasons(steps, longest_prompt)
    else:
        reasons.append("malformed_step")          # nothing else can be compared until this is right
    if str(getattr(wf, "on_new_visit", "")) not in ON_NEW_VISIT_MODES:
        reasons.append("on_new_visit_invalid")
    if handoffs is not None:
        most: Any = getattr(wf, "max_handoffs", None)
        if not _is_whole(most) or not handoffs[0] <= most <= handoffs[1]:
            reasons.append("max_handoffs_invalid")
    return tuple(reasons)


# ── the workflows of a company ───────────────────────────────────────────────────────────────────


@runtime_checkable
class WorkflowStore(Protocol):
    """``(tenant_id, workflow_id)`` → a :class:`Workflow` and its steps. Async: a real adapter does
    I/O. The caller runs :func:`validate_workflow` before ``save``."""

    async def list(self, tenant_id: str) -> "List[Workflow]":
        """The rows of exactly this scope, by ``workflow_id``. A company's list never holds the
        shared ones."""
        ...

    async def list_global(self) -> "List[Workflow]":
        """The shared workflows, by ``workflow_id``."""
        ...

    async def get(self, tenant_id: str,
                  workflow_id: str) -> "Tuple[Optional[Workflow], List[WorkflowStep]]":
        """The workflow and its steps in order; ``(None, [])`` when there is none.

        The company's own row first, then the shared one of that id. The row keeps the
        ``tenant_id`` it is stored under, so a caller that edits a company's rows compares it.
        Another company's row, or an empty ``tenant_id``, answers ``(None, [])``."""
        ...

    async def save(self, wf: Workflow, steps: "List[WorkflowStep]") -> None:
        """Write the header and REPLACE the steps: all of it, or nothing. An adapter calls
        :func:`check_steps_belong` first. A shared workflow is saved under
        :data:`GLOBAL_SCOPE`, which every company reads: who may do that is the host's to check."""
        ...

    async def delete(self, tenant_id: str, workflow_id: str) -> None:
        """Remove the row of exactly this scope, and its steps."""
        ...


def check_steps_belong(wf: Any, steps: "Iterable[Any]") -> None:
    """Refuse a write that names no company or no workflow, or that holds a step of another one:
    writing that step would cross from one company to another. Every adapter calls it before it
    changes anything."""
    if not is_named(wf.tenant_id) or not is_named(wf.workflow_id):
        raise ValueError("a workflow needs a tenant_id and a workflow_id")
    if any(s.tenant_id != wf.tenant_id or s.workflow_id != wf.workflow_id for s in steps):
        raise ValueError("a step does not belong to this workflow (tenant_id/workflow_id mismatch)")


class InMemoryWorkflowStore:
    """Process-local :class:`WorkflowStore`. Default for tests and development."""

    def __init__(self) -> None:
        self._rows: "Dict[Tuple[str, str], Tuple[Workflow, List[WorkflowStep]]]" = {}

    async def list(self, tenant_id: str) -> "List[Workflow]":
        return [wf for (tenant, _), (wf, _) in sorted(self._rows.items(), key=lambda row: row[0])
                if tenant == tenant_id]

    async def list_global(self) -> "List[Workflow]":
        return await self.list(GLOBAL_SCOPE)

    async def get(self, tenant_id: str,
                  workflow_id: str) -> "Tuple[Optional[Workflow], List[WorkflowStep]]":
        for scope in (tenant_id, GLOBAL_SCOPE) if is_named(tenant_id) else ():
            row = self._rows.get((scope, workflow_id))
            if row is not None:
                return row[0], [*row[1]]
        return None, []

    async def save(self, wf: Workflow, steps: "List[WorkflowStep]") -> None:
        check_steps_belong(wf, steps)
        self._rows[(wf.tenant_id, wf.workflow_id)] = (wf, sorted(steps, key=lambda s: s.position))

    async def delete(self, tenant_id: str, workflow_id: str) -> None:
        self._rows.pop((tenant_id, workflow_id), None)


# ── the room each company chose for the step of people ───────────────────────────────────────────


@runtime_checkable
class WorkflowGroupStore(Protocol):
    """``(tenant_id, workflow_id, position)`` → the room a company chose for a step of people."""

    async def get_ref(self, tenant_id: str, workflow_id: str, position: int) -> "Optional[str]":
        """The room this company chose, or ``None``. A store that cannot answer RAISES: ``None`` says
        that nothing was chosen."""
        ...

    async def list_for_workflow(self, tenant_id: str, workflow_id: str) -> "Dict[int, str]":
        """``{position: group_ref}`` of what this company chose in this workflow."""
        ...

    async def set_ref(self, tenant_id: str, workflow_id: str, position: int, group_ref: str) -> None:
        """Choose the room of a step for this company. An empty ``group_ref`` clears the choice."""
        ...

    async def delete_workflow(self, workflow_id: str) -> int:
        """Remove EVERY company's choice for a shared workflow that is being deleted, and say how
        many rows went. For an id that is not shared use :meth:`delete_workflow_for_tenant`: two
        companies may each hold a workflow of the same id."""
        ...

    async def delete_workflow_for_tenant(self, tenant_id: str, workflow_id: str) -> int:
        """Remove this company's choices for a workflow, and say how many rows went."""
        ...


def _one_company(tenant_id: Any) -> bool:
    """Does this name ONE company? The shared scope has no room: a room belongs to somebody."""
    return is_named(tenant_id) and tenant_id != GLOBAL_SCOPE


async def step_group_ref(groups: "Optional[WorkflowGroupStore]", tenant_id: str, workflow_id: str,
                         position: int, *, legacy_group_ref: str = "",
                         step_ref_when_unreadable: bool = False) -> str:
    """The room that takes over at a step of people, for one company; ``""`` is "no room".

    What the company chose wins. When it chose nothing, or ``groups`` is ``None``, the room written
    on its OWN step does (``legacy_group_ref``). A shared step has no room of its own: one written
    there would hand every company's contacts to one company's people, so it is not read.

    When the choice cannot be read the answer is no room, because the company may have chosen another
    one than its step says. ``step_ref_when_unreadable=True`` answers the step's room in that case:
    a conversation may then reach people the company had taken out of the chain."""
    if not _one_company(tenant_id):
        return ""
    own = "" if is_global_workflow_id(workflow_id) else str(legacy_group_ref or "").strip()
    if groups is None:
        return own
    try:
        chosen = await groups.get_ref(tenant_id, workflow_id, position)
        if chosen is not None and not isinstance(chosen, str):
            raise TypeError("a room reference is text")
    except Exception as exc:  # noqa: BLE001 — a store that cannot answer never costs the turn
        logger.warning("event=flow_group_read_failed error=%s", type(exc).__name__)
        return own if step_ref_when_unreadable is True else ""
    return chosen.strip() if chosen else own


async def resolve_step_groups(groups: "Optional[WorkflowGroupStore]", tenant_id: str, workflow_id: str,
                              steps: "Optional[Iterable[Any]]", *, step_ref_when_unreadable: bool = False
                              ) -> "Tuple[List[Any], List[int]]":
    """The steps with each room resolved FOR ONE COMPANY, and the positions that have none yet.

    Every reader of ``step.group_ref`` reads what this returns, never the stored step: the screen
    that says whether the chain can run, and the turn that hands the conversation over. A step stored
    under another scope lends no room (:func:`step_group_ref`, which decides each one)."""
    resolved: "List[Any]" = []
    without_room: "List[int]" = []
    for step in steps or ():
        if step.kind != "human_group":
            resolved.append(step)
            continue
        ref = await step_group_ref(
            groups, tenant_id, workflow_id, step.position,
            legacy_group_ref=step.group_ref if step.tenant_id == tenant_id else "",
            step_ref_when_unreadable=step_ref_when_unreadable)
        if not ref:
            without_room.append(int(step.position))
        resolved.append(replace(step, group_ref=ref))
    return resolved, without_room


class InMemoryWorkflowGroupStore:
    """Process-local :class:`WorkflowGroupStore`. Default for tests and development.

    ``delete_any_id=True`` lets ``delete_workflow`` take the id of a workflow that is not shared. It
    erases the choices of every company that holds a workflow of that id, not only of the one that is
    deleting; without it that call raises ``ValueError``."""

    def __init__(self, *, delete_any_id: bool = False) -> None:
        self._refs: "Dict[Tuple[str, str, int], str]" = {}
        self._delete_any_id = delete_any_id is True

    @staticmethod
    def _position(position: Any) -> int:
        if not _is_whole(position) or position < 0:
            raise ValueError("the position of a step is a whole number, 0 or more")
        return int(position)

    async def get_ref(self, tenant_id: str, workflow_id: str, position: int) -> "Optional[str]":
        return self._refs.get((tenant_id, workflow_id, self._position(position)))

    async def list_for_workflow(self, tenant_id: str, workflow_id: str) -> "Dict[int, str]":
        return {position: ref for (tenant, workflow, position), ref in self._refs.items()
                if tenant == tenant_id and workflow == workflow_id}

    async def set_ref(self, tenant_id: str, workflow_id: str, position: int, group_ref: str) -> None:
        if not _one_company(tenant_id) or not is_named(workflow_id):
            raise ValueError("a room is chosen by one company, for one workflow")
        if group_ref is not None and not isinstance(group_ref, str):
            raise ValueError("a room reference is text")
        key = (tenant_id, workflow_id, self._position(position))
        ref = (group_ref or "").strip()
        if ref:
            self._refs[key] = ref
        else:
            self._refs.pop(key, None)

    def _forget(self, gone: "List[Tuple[str, str, int]]") -> int:
        for key in gone:
            del self._refs[key]
        return len(gone)

    async def delete_workflow(self, workflow_id: str) -> int:
        if not self._delete_any_id and not is_global_workflow_id(workflow_id):
            raise ValueError("only a shared workflow is forgotten for every company at once")
        return self._forget([key for key in self._refs if key[1] == workflow_id])

    async def delete_workflow_for_tenant(self, tenant_id: str, workflow_id: str) -> int:
        return self._forget([key for key in self._refs if key[:2] == (tenant_id, workflow_id)])


__all__ = [
    "WORKFLOW_ID_KEY",
    "GLOBAL_SCOPE",
    "GLOBAL_ID_PREFIX",
    "STEP_KINDS",
    "ON_NEW_VISIT_MODES",
    "DEFAULT_ON_NEW_VISIT",
    "WORKFLOW_REASONS",
    "is_global_workflow_id",
    "mint_global_workflow_id",
    "identity_workflow_id",
    "effective_is_own",
    "plain_role",
    "effective_workflow_id",
    "Workflow",
    "WorkflowStep",
    "workflow_continues_on_new_visit",
    "validate_workflow",
    "WorkflowStore",
    "check_steps_belong",
    "InMemoryWorkflowStore",
    "WorkflowGroupStore",
    "step_group_ref",
    "resolve_step_groups",
    "InMemoryWorkflowGroupStore",
]
