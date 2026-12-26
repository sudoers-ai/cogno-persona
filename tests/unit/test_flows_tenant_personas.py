"""One company's settings for one persona: the row, the store, and the doors that change a few fields."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from cogno_persona.flows import tenant_personas as tps
from cogno_persona.flows.tenant_personas import (
    InMemoryTenantPersonaStore,
    LineRules,
    TenantPersona,
    TenantPersonaStore,
)

HARBOR, ORCHARD = "harbor", "orchard"          # two companies


def a_value_for(f):
    """Something the field does not hold by default."""
    if f.default is None:
        return False
    return (not f.default) if isinstance(f.default, bool) else f"words for {f.name}"


#: A row with every setting changed, so that a door which loses one shows it.
FULL = TenantPersona(HARBOR, "GUIDE", **{f.name: a_value_for(f) for f in fields(TenantPersona)[2:]})


async def stored(*rows):
    store = InMemoryTenantPersonaStore()
    for row in rows:
        await store.upsert(row)
    return store


# ── the row ──────────────────────────────────────────────────────────────────────────────────────


def test_a_new_row_changes_nothing_but_being_there():
    row = TenantPersona(HARBOR, "GUIDE")
    on = {f.name for f in fields(row) if getattr(row, f.name) is True}
    off = {f.name for f in fields(row) if getattr(row, f.name) is False}
    assert on == {"is_enabled", "vision_enabled", "source_line_enabled"}
    assert off == {"is_text_only", "handoff_only_on_request", "group_chatty", "group_curious"}
    assert row.group_any_subject is None
    texts = {f.name for f in fields(row)[2:]} - on - off - {"group_any_subject"}
    assert {getattr(row, name) for name in texts} == {""}


def test_what_the_company_wrote_is_not_in_a_repr():
    said = repr(FULL)
    assert "GUIDE" in said and HARBOR in said
    shown = [f.name for f in fields(FULL) if f"words for {f.name}" in said]
    assert shown == ["max_complexity", "gender", "traits"]


def test_a_row_that_was_read_cannot_be_changed_in_place():
    with pytest.raises(FrozenInstanceError):
        FULL.tenant_id = ORCHARD
    with pytest.raises(FrozenInstanceError):
        RULES.max_chars = 0


# ── the store ────────────────────────────────────────────────────────────────────────────────────


async def test_the_store_keeps_every_field_of_a_row():
    store = await stored(FULL)
    assert isinstance(store, TenantPersonaStore)
    assert await store.get(HARBOR, "GUIDE") == FULL
    assert (await store.get(HARBOR, "GUIDE")).handoff_only_on_request is True
    await store.upsert(TenantPersona(HARBOR, "GUIDE"))
    assert await store.get(HARBOR, "GUIDE") == TenantPersona(HARBOR, "GUIDE"), "a write is the whole row"


async def test_one_company_never_reads_another():
    store = await stored(FULL, TenantPersona(ORCHARD, "CLERK"))
    assert await store.get(ORCHARD, "GUIDE") is None and await store.get(HARBOR, "CLERK") is None
    assert [r.persona_id for r in await store.list_personas(HARBOR)] == ["GUIDE"]
    assert await store.list_personas("") == []


@pytest.mark.parametrize("tenant, persona", [
    ("", "GUIDE"), ("  ", "GUIDE"), (None, "GUIDE"), (HARBOR, ""), (HARBOR, None)])
async def test_a_row_of_nobody_is_not_saved(tenant, persona):
    store = InMemoryTenantPersonaStore()
    with pytest.raises(ValueError, match="tenant_id and a persona_id"):
        await store.upsert(TenantPersona(tenant, persona))
    assert await store.list_personas(tenant) == []


async def test_the_switch_changes_one_field_of_one_row():
    other = replace(FULL, tenant_id=ORCHARD)
    store = await stored(replace(FULL, is_enabled=True), other)
    row = await store.set_enabled(HARBOR, "GUIDE", False)
    assert row == replace(FULL, is_enabled=False) == await store.get(HARBOR, "GUIDE")
    assert (await store.set_enabled(HARBOR, "GUIDE", True)).is_enabled is True
    assert await store.get(ORCHARD, "GUIDE") == other
    assert await store.set_enabled(HARBOR, "CLERK", True) is None
    assert len(await store.list_personas(HARBOR)) == 1, "a switch creates no row"


@pytest.mark.parametrize("value", [None, 0, 1, "", "false", "true"], ids=repr)
async def test_a_switch_takes_a_boolean_and_nothing_else(value):
    store = await stored(FULL)
    with pytest.raises(ValueError, match="enabled must be True or False"):
        await store.set_enabled(HARBOR, "GUIDE", value)
    if value is not None:
        with pytest.raises(ValueError, match="group_chatty must be"):
            await tps.set_persona_faces(store, HARBOR, "GUIDE", group_chatty=value)
        with pytest.raises(ValueError, match="group_curious must be"):
            await tps.set_persona_faces(store, HARBOR, "GUIDE", group_chatty=False, group_curious=value)
    assert await store.get(HARBOR, "GUIDE") == FULL


async def test_what_a_persona_learns_is_kept_beside_the_row():
    store = await stored(FULL, TenantPersona(HARBOR, "CLERK"), TenantPersona(ORCHARD, "GUIDE"))
    assert await store.write_learning(HARBOR, "GUIDE", '{"facts": true}') is True
    assert await store.write_learning(HARBOR, "CLERK", "") is True
    assert await store.write_learning(HARBOR, "NOBODY", "{}") is False
    assert await store.write_learning(ORCHARD, "CLERK", "{}") is False
    assert await store.learning_rows(HARBOR) == {"GUIDE": '{"facts": true}'}
    assert await store.learning_rows(ORCHARD) == {}
    await store.upsert(TenantPersona(HARBOR, "GUIDE"))
    assert await store.learning_rows(HARBOR) == {"GUIDE": '{"facts": true}'}, "a save does not lose it"


# ── speaking in a group without being called ─────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [False, None, 0, 1, "true", "false"], ids=repr)
def test_only_the_literal_true_is_on(value):
    row = TenantPersona(HARBOR, "GUIDE", group_chatty=True, group_curious=value)
    assert tps.persona_faces(row) == (True, False)
    assert tps.persona_faces(replace(row, group_chatty=value, group_curious=True)) == (False, True)
    assert tps.persona_faces(None) == (False, False)


async def test_the_switches_are_read_from_the_stored_row():
    store = await stored(TenantPersona(HARBOR, "GUIDE", group_curious=True))
    assert await tps.read_persona_faces(store, HARBOR, "GUIDE") == (False, True, True)
    assert await tps.read_persona_faces(store, ORCHARD, "GUIDE") == (False, False, False)


@pytest.mark.parametrize("change", [
    {}, {"group_chatty": False}, {"group_curious": False}, {"group_chatty": False, "group_curious": False}],
    ids=["neither", "one", "the other", "both"])
async def test_setting_a_switch_keeps_every_other_field(change):
    store = await stored(FULL)
    expected = replace(FULL, **change)
    assert await tps.set_persona_faces(store, HARBOR, "GUIDE", **change) == (
        expected.group_chatty, expected.group_curious)
    assert await store.get(HARBOR, "GUIDE") == expected
    assert await tps.set_persona_faces(store, HARBOR, "GUIDE", group_chatty=True) == (
        True, expected.group_curious)


async def test_no_door_creates_a_row():
    store = InMemoryTenantPersonaStore()
    assert await tps.set_persona_faces(store, HARBOR, "GUIDE", group_chatty=True) is None
    assert await tps.set_engage_texts(store, HARBOR, "GUIDE", {"greeting": "Hi"}, rules=RULES) is None
    assert await store.list_personas(HARBOR) == []


class WrongRow(InMemoryTenantPersonaStore):
    """A store that answers a row of somebody else."""

    async def get(self, tenant_id, persona_id):
        return self.answer


@pytest.mark.parametrize("answer", [replace(FULL, tenant_id=ORCHARD), replace(FULL, persona_id="CLERK")],
                         ids=["another company", "another persona"])
async def test_a_row_of_somebody_else_is_not_read_and_not_written_back(answer):
    store = WrongRow()
    store.answer = answer
    assert await tps.read_persona_faces(store, HARBOR, "GUIDE") == (False, False, False)
    assert await tps.set_persona_faces(store, HARBOR, "GUIDE", group_chatty=False) is None
    assert await tps.set_engage_texts(store, HARBOR, "GUIDE", {"greeting": "Hi"}, rules=RULES) is None
    assert (await tps.read_engage_texts(store, HARBOR, "GUIDE", rules=RULES))["greeting"]["text"] == ""
    assert store._by_key == {}


# ── the company's own words ──────────────────────────────────────────────────────────────────────


class Refused(ValueError):
    """The host's own error for a line it does not accept."""


def own(raw):
    return json.loads(raw) if raw.startswith("{") else {}


def merge(raw, changes):
    if any(len(line) > 20 for line in changes.values()):
        raise Refused("too_long")
    return json.dumps({k: v for k, v in {**own(raw), **changes}.items() if v})


RULES = LineRules(defaults={"greeting": "Say hello.", "closing": "Say goodbye."},
                  after={"closing": "Never promise a date.", "greeting": "", "unused": "x"},
                  max_chars=20, own=own, merge=merge)


def test_a_screen_reads_each_line_with_its_default_its_limit_and_what_follows():
    row = TenantPersona(HARBOR, "GUIDE", group_engage_texts='{"closing": "Bye!", "gone": "x"}')
    view = tps.engage_texts_view(row, rules=RULES)
    assert view == {
        "greeting": {"text": "", "default": "Say hello.", "limit": 20, "after": ""},
        "closing": {"text": "Bye!", "default": "Say goodbye.", "limit": 20, "after": "Never promise a date."}}
    assert list(view) == ["greeting", "closing"], "the order of the prompt"
    assert tps.engage_texts_view(None, rules=RULES)["closing"]["text"] == ""


async def test_a_line_is_written_and_everything_else_is_kept():
    store = await stored(replace(FULL, group_engage_texts='{"closing": "Bye!"}'))
    view = await tps.set_engage_texts(store, HARBOR, "GUIDE", {"greeting": "Hi!"}, rules=RULES)
    assert {key: line["text"] for key, line in view.items()} == {"greeting": "Hi!", "closing": "Bye!"}
    assert view == await tps.read_engage_texts(store, HARBOR, "GUIDE", rules=RULES)
    row = await store.get(HARBOR, "GUIDE")
    assert replace(row, group_engage_texts="") == replace(FULL, group_engage_texts="")
    await tps.set_engage_texts(store, HARBOR, "GUIDE", {"closing": ""}, rules=RULES)
    assert (await store.get(HARBOR, "GUIDE")).group_engage_texts == '{"greeting": "Hi!"}'


async def test_a_line_the_host_refuses_reaches_the_caller_and_writes_nothing():
    store = await stored(FULL)
    with pytest.raises(Refused, match="too_long"):
        await tps.set_engage_texts(store, HARBOR, "GUIDE", {"greeting": "x" * 21}, rules=RULES)
    with pytest.raises(TypeError, match="merge must return"):
        await tps.set_engage_texts(store, HARBOR, "GUIDE", {"greeting": "Hi"},
                                   rules=replace(RULES, merge=lambda raw, changes: None))
    assert await store.get(HARBOR, "GUIDE") == FULL


async def test_the_lines_of_a_persona_with_no_row_are_the_defaults():
    asked = []
    rules = replace(RULES, own=lambda raw: asked.append(raw) or {})
    view = await tps.read_engage_texts(InMemoryTenantPersonaStore(), HARBOR, "GUIDE", rules=rules)
    assert [line["text"] for line in view.values()] == ["", ""] and asked == [""]


def test_the_smallest_rules():
    rules = LineRules(defaults={"greeting": "Hi"}, after={"greeting": ""}, max_chars=1, own=own, merge=merge)
    assert tps.engage_texts_view(None, rules=rules)["greeting"]["limit"] == 1


def test_a_fixed_line_that_no_screen_would_show_is_refused():
    with pytest.raises(ValueError, match="after"):
        replace(RULES, after={"greeting": ""})


@pytest.mark.parametrize("ceiling", [0, -1, True, 20.0, float("nan"), "20", None], ids=repr)
def test_a_ceiling_nobody_can_compare_is_refused(ceiling):
    with pytest.raises(ValueError, match="max_chars"):
        replace(RULES, max_chars=ceiling)


def test_the_hosts_lines_are_not_in_a_repr():
    assert repr(RULES) == "LineRules(max_chars=20)"
