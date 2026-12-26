"""The chain of hand-offs: its shape, whose chain a contact follows, the stores and the rooms."""

from __future__ import annotations

import logging
from dataclasses import FrozenInstanceError
from inspect import signature
from types import SimpleNamespace

import pytest

from cogno_persona.flows import workflows as wfs
from cogno_persona.flows.workflows import (
    GLOBAL_SCOPE,
    WORKFLOW_REASONS,
    InMemoryWorkflowGroupStore,
    InMemoryWorkflowStore,
    Workflow,
    WorkflowGroupStore,
    WorkflowStep,
    WorkflowStore,
)

HARBOR, ORCHARD = "harbor", "orchard"          # two companies
CHAIN, SHARED = "chain-1", "g:welcome"
VISITOR = ("VISITOR",)


def persona(position, persona_id, *, tenant=HARBOR, workflow=CHAIN, prompt="", **other):
    return WorkflowStep(tenant, workflow, position, "persona", persona_id=persona_id,
                        handoff_prompt=prompt, **other)


def room(position, ref="room-7", *, tenant=HARBOR, workflow=CHAIN, **other):
    return WorkflowStep(tenant, workflow, position, "human_group", group_ref=ref, **other)


def header(tenant=HARBOR, workflow=CHAIN, **other):
    return Workflow(tenant, workflow, **other)


def reasons(steps, wf=None, *, longest_prompt=50, handoffs=(1, 4)):
    return wfs.validate_workflow(wf or header(), steps, longest_prompt=longest_prompt,
                                 handoffs=handoffs)


# ── the shape ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("steps", [
    [persona(0, "guide"), persona(1, "clerk")],
    [persona(0, "guide"), room(1)],
    [persona(0, "guide"), persona(1, "clerk"), persona(2, "guide"), room(3)],
], ids=["two personas", "ends in a room", "a persona comes back later"])
def test_a_good_chain_has_no_reason(steps):
    assert reasons(steps) == ()


@pytest.mark.parametrize("steps, expected", [
    ([], ("too_few_steps",)),
    ([persona(0, "guide")], ("too_few_steps",)),
    ([persona(0, "guide"), persona(3, "clerk")], ("positions_not_contiguous",)),
    ([persona(1, "clerk"), persona(0, "guide")], ("positions_not_contiguous",)),
    ([persona(0, "guide"), persona(0, "clerk")], ("positions_not_contiguous",)),
    ([persona(0, "guide"), persona(1, "guide")], ("persona_repeats",)),
    ([persona(0, "guide"), room(1), persona(2, "clerk")], ("human_group_not_last",)),
    ([persona(0, "guide"), room(1), room(2)], ("human_group_not_last",)),
    ([persona(0, "guide"), WorkflowStep(HARBOR, CHAIN, 1, "kiosk")], ("unknown_kind",)),
    ([persona(0, "guide"), persona(1, "")], ("kind_field_mismatch",)),
    ([persona(0, "guide"), persona(1, "   ")], ("kind_field_mismatch",)),
    ([persona(0, "guide"), persona(1, "clerk", group_ref="room-7")], ("kind_field_mismatch",)),
    ([persona(0, "guide"), room(1, "")], ("kind_field_mismatch",)),
    ([persona(0, "guide"), room(1, " ")], ("kind_field_mismatch",)),
    ([persona(0, "guide"), room(1, persona_id="clerk")], ("kind_field_mismatch",)),
    ([persona(0, "guide", prompt="x" * 51), room(1)], ("handoff_prompt_too_long",)),
    ([persona(0, "guide", prompt="x" * 50), room(1)], ()),
], ids=lambda value: None if isinstance(value, list) else "+".join(value) or "good")
def test_each_reason_of_the_steps(steps, expected):
    assert reasons(steps) == expected


def test_a_repeat_is_read_in_the_order_of_the_positions():
    """Handed over out of order, the two steps that follow each other are still the same persona."""
    steps = [persona(2, "guide"), persona(0, "clerk"), persona(1, "guide")]
    assert reasons(steps) == ("positions_not_contiguous", "persona_repeats")


@pytest.mark.parametrize("bad", [
    persona("1", "clerk"), persona(True, "clerk"), persona(1.0, "clerk"), persona(None, "clerk"),
    persona(float("nan"), "clerk"), persona(1, None), persona(1, "clerk", group_ref=None),
    persona(1, "clerk", prompt=None), persona(1, 7), WorkflowStep(HARBOR, CHAIN, 1, None),
], ids=["text", "a boolean", "a float", "no position", "nan", "no persona", "no room field", "no prompt",
        "a number for a persona", "no kind"])
def test_a_step_of_the_wrong_types_is_a_reason_and_never_an_exception(bad):
    assert reasons([persona(0, "guide"), bad]) == ("malformed_step",)
    assert reasons([bad, persona(0, "guide")], header(on_new_visit="maybe")) == (
        "malformed_step", "on_new_visit_invalid")


@pytest.mark.parametrize("mode", ["restart", "continue"])
def test_the_two_modes_of_a_new_visit_are_accepted(mode):
    assert reasons([persona(0, "guide"), room(1)], header(on_new_visit=mode)) == ()


@pytest.mark.parametrize("mode", ["Restart", "", None, "keep"])
def test_any_other_mode_is_a_reason(mode):
    assert reasons([persona(0, "guide"), room(1)], header(on_new_visit=mode)) == ("on_new_visit_invalid",)


@pytest.mark.parametrize("most, expected", [
    (1, ()), (4, ()), (0, ("max_handoffs_invalid",)), (5, ("max_handoffs_invalid",)),
    (-1, ("max_handoffs_invalid",)), (10 ** 4000, ("max_handoffs_invalid",)),
    (float("inf"), ("max_handoffs_invalid",)), (float("nan"), ("max_handoffs_invalid",)),
    (2.0, ("max_handoffs_invalid",)), (True, ("max_handoffs_invalid",)), ("2", ("max_handoffs_invalid",)),
    (None, ("max_handoffs_invalid",)),
], ids=["fewest", "most", "zero", "over", "negative", "huge", "inf", "nan", "float", "boolean", "text",
        "none"])
def test_how_many_handoffs_a_chain_allows_is_bounded(most, expected):
    assert reasons([persona(0, "guide"), room(1)], header(max_handoffs=most)) == expected


def test_the_fewest_may_be_the_most():
    steps = [persona(0, "guide"), room(1)]
    assert reasons(steps, header(max_handoffs=2), handoffs=(2, 2)) == ()
    assert reasons(steps, header(max_handoffs=3), handoffs=(2, 2)) == ("max_handoffs_invalid",)


def test_without_bounds_the_caller_checks_them():
    assert reasons([persona(0, "guide"), room(1)], header(max_handoffs=float("inf")), handoffs=None) == ()


@pytest.mark.parametrize("bounds", [
    (0, 4), (4, 1), (1, float("inf")), (True, 4), ("1", "4"), (1,), (1, 2, 3), 4, ()],
    ids=str)
def test_bounds_that_bound_nothing_are_refused(bounds):
    with pytest.raises(ValueError, match="handoffs"):
        reasons([persona(0, "guide"), room(1)], handoffs=bounds)


@pytest.mark.parametrize("ceiling", [-1, float("nan"), float("inf"), True, "50", None], ids=str)
def test_a_ceiling_nobody_can_compare_is_refused(ceiling):
    with pytest.raises(ValueError, match="longest_prompt"):
        reasons([persona(0, "guide"), room(1)], longest_prompt=ceiling)


def test_a_ceiling_of_zero_accepts_no_prompt():
    assert reasons([persona(0, "guide"), room(1)], longest_prompt=0) == ()
    assert reasons([persona(0, "guide", prompt="x"), room(1)], longest_prompt=0) == (
        "handoff_prompt_too_long",)


def test_the_reasons_are_a_closed_list_and_every_one_can_happen():
    everything = [
        *reasons([room(0, persona_id="clerk", handoff_prompt="x" * 60), persona(2, "guide"),
                  persona(3, "guide"), WorkflowStep(HARBOR, CHAIN, 4, "kiosk")],
                 header(on_new_visit="", max_handoffs=0)),
        *reasons([persona("0", "guide")])]
    assert set(everything) == set(WORKFLOW_REASONS)
    assert [r for r in WORKFLOW_REASONS if r in everything[:-2]] == everything[:-2], "in the listed order"


def test_the_headers_defaults_are_the_careful_ones():
    wf = header()
    assert (wf.name, wf.max_handoffs, wf.back_allowed, wf.on_new_visit) == ("", 1, False, "continue")


@pytest.mark.parametrize("row, field", [(header(), "tenant_id"), (persona(0, "guide"), "group_ref")],
                         ids=["the header", "a step"])
def test_a_row_that_was_read_cannot_be_changed_in_place(row, field):
    with pytest.raises(FrozenInstanceError):
        setattr(row, field, ORCHARD)


def test_what_the_company_wrote_is_not_in_a_repr():
    said = repr(header(name="A quiet name")) + repr(persona(0, "guide", prompt="Be brief"))
    assert "quiet" not in said and "brief" not in said and "guide" in said


@pytest.mark.parametrize("mode, keeps", [
    ("restart", False), (" Restart ", False), ("continue", True), ("", True), (None, True),
    ("other", True)])
def test_only_an_explicit_restart_loses_the_position(mode, keeps):
    assert wfs.workflow_continues_on_new_visit(SimpleNamespace(on_new_visit=mode)) is keeps
    assert wfs.workflow_continues_on_new_visit(None) is True


# ── the ids ──────────────────────────────────────────────────────────────────────────────────────


def test_a_shared_id_is_told_apart():
    fresh = {wfs.mint_global_workflow_id() for _ in range(50)}
    assert len(fresh) == 50 and all(wfs.is_global_workflow_id(i) and len(i) == 34 for i in fresh)
    assert wfs.is_global_workflow_id(SHARED)
    assert not any(wfs.is_global_workflow_id(i) for i in (CHAIN, "", "ag:x", None, 7))


def test_the_scope_of_the_shared_workflows_is_the_value_that_is_stored():
    """Databases hold it in the rows they already have: another value would hide every shared chain."""
    assert GLOBAL_SCOPE == "*"


# ── whose workflow ───────────────────────────────────────────────────────────────────────────────


def contact(role="visitor", **extra):
    return SimpleNamespace(role=role, extra=extra)


COMPANY = SimpleNamespace(base_workflow_id=" base-chain ")


@pytest.mark.parametrize("value, expected", [
    ("mine", "mine"), ("  mine ", "mine"), ("", None), ("  ", None), (None, None), (7, None),
    (["mine"], None)])
def test_the_contacts_own_workflow(value, expected):
    who = contact(workflow_id=value)
    assert wfs.identity_workflow_id(who) == expected
    assert wfs.effective_is_own(who) is (expected is not None)


@pytest.mark.parametrize("who", [None, contact(), SimpleNamespace(extra=None), SimpleNamespace(extra="x")],
                         ids=["nobody", "an empty extra", "no extra", "an unreadable extra"])
def test_nobody_has_a_workflow_that_was_not_given(who):
    assert wfs.identity_workflow_id(who) is None and wfs.effective_is_own(who) is False


def test_the_own_workflow_wins_for_any_role():
    assert wfs.effective_workflow_id(contact("OWNER", workflow_id="mine"), COMPANY, roles=VISITOR) == "mine"


@pytest.mark.parametrize("role", ["VISITOR", "visitor", " Visitor "])
def test_the_base_workflow_is_for_the_roles_that_were_named(role):
    assert wfs.effective_workflow_id(contact(role), COMPANY, roles=VISITOR) == "base-chain"
    assert wfs.effective_workflow_id(contact(role), COMPANY, roles="visitor") == "base-chain"


@pytest.mark.parametrize("role", ["STAFF", "", "  ", None, 7, "V", "VISITORS"])
def test_any_other_role_enters_no_chain(role):
    """The missing and the unknown included; and one role given as a text is not read by its letters."""
    for roles in (VISITOR, "visitor", ("", " ", None, "visitor"), ()):
        assert wfs.effective_workflow_id(contact(role), COMPANY, roles=roles) == ""
    assert wfs.effective_workflow_id(SimpleNamespace(), COMPANY, roles=VISITOR) == ""


def test_the_host_may_read_an_unknown_role_as_a_visitor():
    def reads(role):
        return "STAFF" if role == "STAFF" else "VISITOR"
    assert wfs.effective_workflow_id(contact(None), COMPANY, roles=VISITOR, role_of=reads) == "base-chain"
    assert wfs.effective_workflow_id(contact("STAFF"), COMPANY, roles=VISITOR, role_of=reads) == ""


@pytest.mark.parametrize("answer", ["visitor", " Visitor ", "VISITOR"])
def test_the_role_the_host_answers_is_compared_as_every_other_one(answer):
    """However the host writes it: an answer in lower case does not keep everybody out of the chain."""
    who = contact("anything")
    for roles in (VISITOR, "visitor"):
        assert wfs.effective_workflow_id(who, COMPANY, roles=roles, role_of=lambda _: answer) == "base-chain"
    assert wfs.effective_workflow_id(who, COMPANY, roles=("STAFF",), role_of=lambda _: answer) == ""


@pytest.mark.parametrize("answer", ["", "  ", None])
def test_a_host_that_answers_no_role_puts_nobody_in_the_chain(answer):
    for roles in (VISITOR, ("", "visitor")):
        assert wfs.effective_workflow_id(contact(), COMPANY, roles=roles, role_of=lambda _: answer) == ""


@pytest.mark.parametrize("base", ["", "  ", None, 7])
def test_a_company_without_a_base_has_no_chain(base):
    company = SimpleNamespace(base_workflow_id=base)
    assert wfs.effective_workflow_id(contact(), company, roles=VISITOR) == ""
    assert wfs.effective_workflow_id(contact(), None, roles=VISITOR) == ""


# ── the workflows of a company ───────────────────────────────────────────────────────────────────


async def _stored(*rows):
    store = InMemoryWorkflowStore()
    for tenant, workflow, name in rows:
        await store.save(header(tenant, workflow, name=name),
                         [persona(0, "guide", tenant=tenant, workflow=workflow),
                          room(1, tenant=tenant, workflow=workflow)])
    return store


def test_the_stores_are_the_ports():
    assert isinstance(InMemoryWorkflowStore(), WorkflowStore)
    assert isinstance(InMemoryWorkflowGroupStore(), WorkflowGroupStore)


async def test_steps_come_back_in_order_and_are_the_readers_own():
    store = InMemoryWorkflowStore()
    await store.save(header(name="Tour"), [room(2), persona(0, "guide"), persona(1, "clerk")])
    wf, steps = await store.get(HARBOR, CHAIN)
    assert wf.name == "Tour" and [s.position for s in steps] == [0, 1, 2]
    steps.clear()
    assert len((await store.get(HARBOR, CHAIN))[1]) == 3


async def test_a_save_replaces_the_steps():
    store = await _stored((HARBOR, CHAIN, "Tour"))
    await store.save(header(name="Short"), [persona(0, "clerk")])
    wf, steps = await store.get(HARBOR, CHAIN)
    assert wf.name == "Short" and [s.persona_id for s in steps] == ["clerk"]


@pytest.mark.parametrize("stray", [
    persona(1, "clerk", tenant=ORCHARD), persona(1, "clerk", workflow="chain-2"), persona(None, "clerk")],
    ids=["another company", "another workflow", "a position nobody can order"])
async def test_a_refused_save_changes_nothing(stray):
    store = await _stored((HARBOR, CHAIN, "Tour"))
    before = await store.get(HARBOR, CHAIN)
    with pytest.raises((ValueError, TypeError)):
        await store.save(header(name="Broken"), [persona(0, "guide"), stray])
    assert await store.get(HARBOR, CHAIN) == before


@pytest.mark.parametrize("tenant, workflow", [
    ("", CHAIN), ("  ", CHAIN), (None, CHAIN), (HARBOR, ""), (HARBOR, None)])
async def test_a_row_of_nobody_is_not_saved(tenant, workflow):
    store = InMemoryWorkflowStore()
    with pytest.raises(ValueError, match="tenant_id and a workflow_id"):
        await store.save(header(tenant, workflow), [])
    assert await store.list(tenant) == []


async def test_one_company_never_reads_another():
    store = await _stored((HARBOR, CHAIN, "Harbor's"), (ORCHARD, "chain-2", "Orchard's"))
    assert await store.get(ORCHARD, CHAIN) == (None, [])
    assert [w.name for w in await store.list(ORCHARD)] == ["Orchard's"]
    assert await store.list_global() == []


async def test_a_shared_workflow_is_read_by_every_company_and_listed_apart():
    store = await _stored((GLOBAL_SCOPE, SHARED, "Shared"), (HARBOR, CHAIN, "Harbor's"))
    for tenant in (HARBOR, ORCHARD, GLOBAL_SCOPE):
        wf, steps = await store.get(tenant, SHARED)
        assert wf.tenant_id == GLOBAL_SCOPE and len(steps) == 2
    assert [w.name for w in await store.list(HARBOR)] == ["Harbor's"]
    assert [w.name for w in await store.list_global()] == ["Shared"]
    assert await store.get(GLOBAL_SCOPE, CHAIN) == (None, [])


async def test_the_companys_own_row_comes_before_the_shared_one():
    store = await _stored((GLOBAL_SCOPE, CHAIN, "Shared"), (HARBOR, CHAIN, "Harbor's"))
    assert (await store.get(HARBOR, CHAIN))[0].name == "Harbor's"
    assert (await store.get(ORCHARD, CHAIN))[0].name == "Shared"
    await store.delete(HARBOR, CHAIN)
    assert (await store.get(HARBOR, CHAIN))[0].name == "Shared", "the delete took one scope, not both"
    await store.delete(HARBOR, CHAIN)                                   # nothing there: nothing happens
    assert len(await store.list_global()) == 1


@pytest.mark.parametrize("tenant", ["", " ", None])
async def test_an_empty_company_id_does_not_read_the_shared_ones(tenant):
    store = await _stored((GLOBAL_SCOPE, SHARED, "Shared"))
    assert await store.get(tenant, SHARED) == (None, [])


async def test_a_list_is_ordered_by_id():
    store = await _stored(*[(HARBOR, i, i) for i in ("c", "a", "b")])
    assert [w.workflow_id for w in await store.list(HARBOR)] == ["a", "b", "c"]


# ── the room of each company ─────────────────────────────────────────────────────────────────────


async def test_a_room_is_chosen_changed_and_cleared():
    groups = InMemoryWorkflowGroupStore()
    assert await groups.get_ref(HARBOR, SHARED, 1) is None
    await groups.set_ref(HARBOR, SHARED, 0, "room-0")
    assert await groups.list_for_workflow(HARBOR, SHARED) == {0: "room-0"}
    await groups.set_ref(HARBOR, SHARED, 0, "")
    await groups.set_ref(HARBOR, SHARED, 1, " room-1 ")
    assert await groups.get_ref(HARBOR, SHARED, 1) == "room-1"
    await groups.set_ref(HARBOR, SHARED, 3, "room-3")
    await groups.set_ref(HARBOR, SHARED, 1, "room-2")
    assert await groups.list_for_workflow(HARBOR, SHARED) == {1: "room-2", 3: "room-3"}
    await groups.set_ref(HARBOR, SHARED, 1, "  ")
    await groups.set_ref(HARBOR, SHARED, 3, None)
    assert await groups.list_for_workflow(HARBOR, SHARED) == {}


async def test_a_room_belongs_to_one_company_one_workflow_and_one_step():
    groups = InMemoryWorkflowGroupStore()
    await groups.set_ref(HARBOR, SHARED, 1, "room-1")
    for tenant, workflow, position in [(ORCHARD, SHARED, 1), (HARBOR, "g:other", 1), (HARBOR, SHARED, 2)]:
        assert await groups.get_ref(tenant, workflow, position) is None
    assert await groups.list_for_workflow(ORCHARD, SHARED) == {}
    assert await groups.list_for_workflow(HARBOR, "g:other") == {}


@pytest.mark.parametrize("tenant, workflow, position, ref", [
    ("", SHARED, 1, "r"), (GLOBAL_SCOPE, SHARED, 1, "r"), (None, SHARED, 1, "r"), (HARBOR, " ", 1, "r"),
    (HARBOR, SHARED, -1, "r"), (HARBOR, SHARED, True, "r"), (HARBOR, SHARED, 1.0, "r"),
    (HARBOR, SHARED, "1", "r"), (HARBOR, SHARED, 1, 7)])
async def test_a_choice_that_names_no_place_is_refused(tenant, workflow, position, ref):
    groups = InMemoryWorkflowGroupStore()
    with pytest.raises(ValueError):
        await groups.set_ref(tenant, workflow, position, ref)
    assert groups._refs == {}


async def _chosen(**options):
    groups = InMemoryWorkflowGroupStore(**options)
    for tenant, workflow in [(HARBOR, SHARED), (ORCHARD, SHARED), (HARBOR, CHAIN), (ORCHARD, CHAIN)]:
        await groups.set_ref(tenant, workflow, 1, f"{tenant}-room")
        await groups.set_ref(tenant, workflow, 2, f"{tenant}-room")
    return groups


async def test_deleting_a_shared_workflow_forgets_every_companys_room():
    groups = await _chosen()
    assert await groups.delete_workflow(SHARED) == 4
    assert await groups.get_ref(ORCHARD, SHARED, 1) is None
    assert await groups.get_ref(ORCHARD, CHAIN, 1) == "orchard-room"
    assert await groups.delete_workflow(SHARED) == 0


async def test_deleting_a_companys_workflow_leaves_the_others_room():
    groups = await _chosen()
    assert await groups.delete_workflow_for_tenant(HARBOR, CHAIN) == 2
    assert await groups.get_ref(HARBOR, CHAIN, 1) is None
    assert await groups.get_ref(HARBOR, SHARED, 1) == "harbor-room"
    assert await groups.get_ref(ORCHARD, CHAIN, 1) == "orchard-room"


@pytest.mark.parametrize("option", [None, False, "yes", 1])
async def test_an_id_that_is_not_shared_is_not_forgotten_for_everybody(option):
    groups = await _chosen(**({} if option is None else {"delete_any_id": option}))
    with pytest.raises(ValueError, match="shared"):
        await groups.delete_workflow(CHAIN)
    assert await groups.get_ref(HARBOR, CHAIN, 1) == "harbor-room"


async def test_the_option_forgets_any_id_for_everybody():
    groups = await _chosen(delete_any_id=True)
    assert await groups.delete_workflow(CHAIN) == 4
    assert await groups.get_ref(ORCHARD, SHARED, 1) == "orchard-room"


class Unreadable:
    """A group store that answers what it was told to, or raises it."""

    def __init__(self, answer):
        self.answer = answer

    async def get_ref(self, tenant_id, workflow_id, position):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


async def test_the_companys_choice_wins_over_the_step():
    groups = await _chosen()
    assert await wfs.step_group_ref(groups, HARBOR, CHAIN, 1, legacy_group_ref="step-room") == "harbor-room"
    assert await wfs.step_group_ref(groups, HARBOR, CHAIN, 5, legacy_group_ref=" step-room ") == "step-room"
    assert await wfs.step_group_ref(None, HARBOR, CHAIN, 1, legacy_group_ref="step-room") == "step-room"
    assert await wfs.step_group_ref(Unreadable(" room-9 "), HARBOR, CHAIN, 1) == "room-9"
    assert await wfs.step_group_ref(groups, HARBOR, CHAIN, 5) == ""
    assert await wfs.step_group_ref(groups, HARBOR, CHAIN, 5, legacy_group_ref=None) == ""


async def test_the_room_written_on_a_shared_step_is_nobodys():
    groups = InMemoryWorkflowGroupStore()
    for store in (groups, None):
        assert await wfs.step_group_ref(store, HARBOR, SHARED, 1, legacy_group_ref="step-room") == ""


@pytest.mark.parametrize("tenant", ["", "  ", None, GLOBAL_SCOPE])
async def test_no_company_has_no_room(tenant):
    for store in (Unreadable("room-1"), None):
        assert await wfs.step_group_ref(store, tenant, CHAIN, 1, legacy_group_ref="step-room") == ""


@pytest.mark.parametrize("answer", [RuntimeError("secret-dsn"), 7, True, ["room-1"]],
                         ids=["raises", "a number", "a boolean", "a list"])
async def test_a_choice_that_cannot_be_read_is_no_room(answer, caplog):
    groups = Unreadable(answer)
    with caplog.at_level(logging.WARNING, logger="cogno_persona.flows.workflows"):
        assert await wfs.step_group_ref(groups, HARBOR, CHAIN, 1, legacy_group_ref="step-room") == ""
    kind = "RuntimeError" if isinstance(answer, Exception) else "TypeError"
    assert [r.getMessage() for r in caplog.records] == [f"event=flow_group_read_failed error={kind}"]
    assert "secret-dsn" not in caplog.text


async def test_a_chain_whose_rooms_cannot_be_read_has_none(caplog):
    """The room written on the step may be one the company already left: nobody is sent there."""
    groups = Unreadable(RuntimeError("down"))
    steps = [persona(0, "guide"), room(1, "step-room")]
    with caplog.at_level(logging.WARNING, logger="cogno_persona.flows.workflows"):
        resolved, without = await wfs.resolve_step_groups(groups, HARBOR, CHAIN, steps)
    assert resolved == [steps[0], room(1, "")] and without == [1]
    assert [r.getMessage() for r in caplog.records] == ["event=flow_group_read_failed error=RuntimeError"]


@pytest.mark.parametrize("reader, asks", [
    (wfs.step_group_ref, ["groups", "tenant_id", "workflow_id", "position", "legacy_group_ref"]),
    (wfs.resolve_step_groups, ["groups", "tenant_id", "workflow_id", "steps"])],
    ids=["one step", "the chain"])
def test_no_option_lends_the_steps_room_when_the_choice_cannot_be_read(reader, asks):
    assert list(signature(reader).parameters) == asks


async def test_every_step_is_resolved_for_one_company():
    groups = InMemoryWorkflowGroupStore()
    await groups.set_ref(HARBOR, SHARED, 1, "harbor-room")
    shared = {"tenant": GLOBAL_SCOPE, "workflow": SHARED}
    steps = [persona(0, "guide", **shared), room(1, "", **shared)]
    resolved, without = await wfs.resolve_step_groups(groups, HARBOR, SHARED, steps)
    assert resolved == [steps[0], room(1, "harbor-room", **shared)] and without == []
    resolved, without = await wfs.resolve_step_groups(groups, ORCHARD, SHARED, steps)
    assert resolved == steps and without == [1]
    assert steps[1].group_ref == "", "the stored step is not touched"


@pytest.mark.parametrize("scope, expected", [(HARBOR, "step-room"), (ORCHARD, ""), (GLOBAL_SCOPE, "")])
async def test_only_the_companys_own_step_lends_its_room(scope, expected):
    """The id here says nothing: the scope the step is stored under does."""
    step = room(4, "step-room", tenant=scope)
    resolved, without = await wfs.resolve_step_groups(None, HARBOR, CHAIN, [step])
    assert resolved[0].group_ref == expected and without == ([] if expected else [4])


async def test_no_steps_resolve_to_none():
    assert await wfs.resolve_step_groups(None, HARBOR, CHAIN, None) == ([], [])
