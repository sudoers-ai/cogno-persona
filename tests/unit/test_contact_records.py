"""The store of what is kept about a person: reading, writing inside limits, and forgetting."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from cogno_persona.contact.access import FORGET, READ, WRITE, ContactAccess, ContactRefused
from cogno_persona.contact.memo import ContactRecord
from cogno_persona.contact.records import (
    FORGET_PARTS,
    FORGET_STATES,
    RECORD,
    UNREMOVED_REASONS,
    ContactRecordStore,
    ContactStoreError,
    Forgotten,
    InMemoryContactRecordStore,
    ListLimits,
    Reading,
    RecordLimits,
    Unremoved,
    checked_record,
    forget_person,
    read_record,
    write_record,
)

HARBOR, ORCHARD = "harbor", "orchard"          # two companies
SECRET = "keeps-bees-behind-the-lighthouse"
PARTS = ("memo", "affinity", "memo_learned", "affinity_learned", "learned_tombstones", "no_group_learning")


def who(*allowed, tenant=HARBOR, person="p-17"):
    return ContactAccess(tenant, person, "CLERK", lambda role, action: action in allowed)


def item(text="knits", **more):
    return {"id": "i-1", "text": text, "at": 3.5, "origin_sha": "d-1", **more}


LIMITS = RecordLimits(memo_chars=60, affinity_chars=20, memo_learned=ListLimits(2, 12),
                      affinity_learned=ListLimits(3, 30), item_chars=10, places=2, tombstones=2)

FULL = ContactRecord(HARBOR, "p-17", memo=SECRET, affinity="old maps", memo_learned=[item("late")],
                     affinity_learned=[item("figs")], learned_tombstones=["d-0"], no_group_learning=True)


async def kept(*rows):
    store = InMemoryContactRecordStore()
    for row in rows:
        assert await store.replace(None, row, mark=0) is True
    return store


def seen(record, *, mark=0, tenant=HARBOR, person="p-17"):
    return Reading(tenant, person, record, mark)


# ── reading ──────────────────────────────────────────────────────────────────────────────────────


async def test_one_company_never_reads_anothers_person():
    theirs = ContactRecord(ORCHARD, "p-17", memo="another company's")
    neighbour = ContactRecord(HARBOR, "p-18", memo="another person's")
    store = await kept(FULL, theirs, neighbour)
    assert await read_record(who(READ), store) == seen(FULL)
    assert await read_record(who(READ, tenant=ORCHARD), store) == seen(theirs, tenant=ORCHARD)
    assert await read_record(who(READ, person="p-18"), store) == seen(neighbour, person="p-18")
    assert (await read_record(who(READ, tenant=ORCHARD, person="p-18"), store)).record is None


@pytest.mark.parametrize("answer", [replace(FULL, tenant_id=ORCHARD), replace(FULL, person_id="p-18"), None],
                         ids=["another company", "another person", "nothing"])
async def test_what_a_store_answers_for_somebody_else_is_not_an_answer(answer):
    class Mixed(InMemoryContactRecordStore):
        async def get(self, tenant_id, person_id):
            return answer
    assert await read_record(who(READ), Mixed()) == seen(None)


def test_what_was_read_is_not_in_a_repr():
    assert repr(seen(FULL, mark=4)) == "Reading(tenant_id='harbor', mark=4)"


async def test_each_door_asks_its_own_action_before_it_touches_the_store():
    class Closed:
        def __getattr__(self, name):
            raise AssertionError("the store was touched")
    for door, others in ((lambda a: read_record(a, Closed()), (WRITE, FORGET)),
                         (lambda a: write_record(a, Closed(), FULL, before=seen(None), limits=LIMITS),
                          (READ, FORGET)),
                         (lambda a: forget_person(a, Closed()), (READ, WRITE))):
        with pytest.raises(ContactRefused, match="^role_refused$"):
            await door(who(*others))


async def test_the_memory_store_hands_out_copies():
    store = await kept(FULL)
    first = await store.get(HARBOR, "p-17")
    first.memo_learned[0]["text"] = "changed"
    assert await store.get(HARBOR, "p-17") == FULL
    mine = replace(FULL, person_id="p-19", affinity_learned=[item("figs")])
    await store.replace(None, mine, mark=0)
    mine.affinity_learned[0]["text"] = "changed"
    assert (await store.get(HARBOR, "p-19")).affinity_learned == [item("figs")]
    assert isinstance(store, ContactRecordStore)


@pytest.mark.parametrize("row", [ContactRecord("", "p-17"), ContactRecord(HARBOR, " ")],
                         ids=["no company", "no person"])
async def test_the_memory_store_keeps_nothing_of_nobody(row):
    with pytest.raises(ValueError, match="^a record needs a tenant_id and a person_id$"):
        await InMemoryContactRecordStore().replace(None, row, mark=0)


# ── writing ──────────────────────────────────────────────────────────────────────────────────────


async def test_a_write_replaces_the_record_that_was_read():
    store = await kept(FULL)
    after = replace(FULL, memo="prefers mornings")
    assert await write_record(who(WRITE), store, after, before=seen(FULL), limits=LIMITS) is True
    assert await store.get(HARBOR, "p-17") == after


async def test_a_first_write_needs_an_empty_place():
    store = InMemoryContactRecordStore()
    assert await write_record(who(WRITE), store, FULL, before=seen(None), limits=LIMITS) is True
    late = replace(FULL, memo="x")
    assert await write_record(who(WRITE), store, late, before=seen(None), limits=LIMITS) is False
    assert await store.get(HARBOR, "p-17") == FULL


async def test_the_second_of_two_writers_does_not_erase_the_first():
    store = await kept(FULL)
    first, second = replace(FULL, memo="one"), replace(FULL, memo="two")
    assert await write_record(who(WRITE), store, first, before=seen(FULL), limits=LIMITS) is True
    assert await write_record(who(WRITE), store, second, before=seen(FULL), limits=LIMITS) is False
    assert (await store.get(HARBOR, "p-17")).memo == "one"


@pytest.mark.parametrize("at_reading, at_forgetting, at_writing", [
    (FULL, FULL, None), (None, None, None), (None, FULL, None), (FULL, FULL, FULL), (None, None, FULL),
], ids=["a record", "nothing", "nothing, and then a record", "a record that came back the same",
        "nothing, and a new record after"])
async def test_who_read_before_a_forgetting_writes_nothing_after_it(at_reading, at_forgetting, at_writing):
    """A learner reads, asks a model over what the person said, and writes. When the person is forgotten in
    between, what it read says nothing of it: the mark does."""
    store = InMemoryContactRecordStore()

    async def put(row):
        if row != await store.get(HARBOR, "p-17"):
            assert await store.replace(None, row, mark=await store.forget_mark(HARBOR, "p-17"))
    await put(at_reading)
    read = await read_record(who(READ), store)
    assert read.record == at_reading
    await put(at_forgetting)
    assert await forget_person(who(FORGET), store)
    await put(at_writing)
    late = replace(FULL, memo="written late")
    assert await write_record(who(WRITE), store, late, before=read, limits=LIMITS) is False
    assert await store.get(HARBOR, "p-17") == at_writing
    again = await read_record(who(READ), store)
    assert await write_record(who(WRITE), store, late, before=again, limits=LIMITS) is True


async def test_a_forgetting_while_somebody_is_reading_is_seen_too():
    """The mark is read before the record, so the answer of a slow read is never newer than its mark."""
    class Slow(InMemoryContactRecordStore):
        async def get(self, tenant_id, person_id):
            await self.delete(tenant_id, person_id)
            return await super().get(tenant_id, person_id)
    store = Slow()
    read = await read_record(who(READ), store)
    assert await write_record(who(WRITE), store, FULL, before=read, limits=LIMITS) is False


async def test_what_is_left_of_a_forgotten_person_does_not_name_them():
    """The mark is the company's: a neighbour's write has to read again, and another company's does not."""
    store = await kept(FULL)
    neighbour = await read_record(who(READ, person="p-18"), store)
    theirs = await read_record(who(READ, tenant=ORCHARD), store)
    assert await forget_person(who(FORGET), store)
    assert "p-17" not in repr(vars(store))
    row = ContactRecord(HARBOR, "p-18", memo="another person's")
    assert await write_record(who(WRITE, person="p-18"), store, row, before=neighbour, limits=LIMITS) is False
    neighbour = await read_record(who(READ, person="p-18"), store)
    assert await write_record(who(WRITE, person="p-18"), store, row, before=neighbour, limits=LIMITS) is True
    row = ContactRecord(ORCHARD, "p-17", memo="another company's")
    assert await write_record(who(WRITE, tenant=ORCHARD), store, row, before=theirs, limits=LIMITS) is True


@pytest.mark.parametrize("record, before", [
    (replace(FULL, tenant_id=ORCHARD), seen(None)), (replace(FULL, person_id="p-18"), seen(None)),
    (FULL, seen(None, tenant=ORCHARD)), (FULL, seen(None, person="p-18")),
], ids=["to another company", "to another person", "over another company's", "over another person's"])
async def test_a_write_about_somebody_else_is_refused(record, before):
    store = InMemoryContactRecordStore()
    with pytest.raises(ContactRefused, match="^another_contact$"):
        await write_record(who(WRITE), store, record, before=before, limits=LIMITS)
    assert store._by_key == {}


@pytest.mark.parametrize("answer", [None, 1, "UPDATE 0"], ids=["none", "one", "a text"])
async def test_only_the_literal_true_of_a_store_is_a_write(answer):
    class Vague(InMemoryContactRecordStore):
        async def replace(self, before, after, *, mark):
            return answer
    assert await write_record(who(WRITE), Vague(), FULL, before=seen(None), limits=LIMITS) is False


@pytest.mark.parametrize("before", [None, FULL], ids=["nothing", "a record"])
async def test_a_write_needs_what_a_read_answered(before):
    store = InMemoryContactRecordStore()
    with pytest.raises(TypeError, match="^before must be the Reading that read_record answered$"):
        await write_record(who(WRITE), store, FULL, before=before, limits=LIMITS)
    assert store._by_key == {}


@pytest.mark.parametrize("mark", [None, True, -1, 1.5, "7"], ids=["none", "a boolean", "negative", "a float",
                                                                "digits"])
async def test_a_store_with_no_mark_is_not_read(mark):
    class Unmarked(InMemoryContactRecordStore):
        async def forget_mark(self, tenant_id, person_id):
            return mark
    with pytest.raises(ValueError, match="^the store's forgetting mark must be a whole number, 0 or more$"):
        await read_record(who(READ), Unmarked())


async def test_a_store_that_fails_is_named_by_its_class_alone():
    """The error of a database quotes the row, and the row is about a person."""
    class Broken(InMemoryContactRecordStore):
        async def get(self, tenant_id, person_id):
            raise ConnectionError(SECRET)

        async def replace(self, before, after, *, mark):
            raise TimeoutError(after.memo)

    class NoMark(InMemoryContactRecordStore):
        async def forget_mark(self, tenant_id, person_id):
            raise PermissionError(SECRET)
    for call, name in ((read_record(who(READ), Broken()), "ConnectionError"),
                       (read_record(who(READ), NoMark()), "PermissionError"),
                       (write_record(who(WRITE), Broken(), FULL, before=seen(None), limits=LIMITS),
                        "TimeoutError")):
        with pytest.raises(ContactStoreError) as error:
            await call
        assert str(error.value) == f"the store raised {name}"
        assert error.value.__context__ is None and error.value.__cause__ is None


async def test_a_record_over_its_limits_is_not_written():
    store = await kept(FULL)
    with pytest.raises(ValueError):
        await write_record(who(WRITE), store, replace(FULL, memo="m" * 61), before=seen(FULL), limits=LIMITS)
    assert await store.get(HARBOR, "p-17") == FULL


GROUP_A, GROUP_B, GROUP_C = ({"origin": "group", "room": f"room-{name}"} for name in "abc")


@pytest.mark.parametrize("change", [
    {"memo": "m" * 60, "affinity": "a" * 20},
    {"memo_learned": [item("123456"), item("123456")]},
    {"memo_learned": [item("123456"), item("123456"), item("123456", **GROUP_A), item("123456", **GROUP_A)]},
    {"affinity_learned": [item("1234567890")] * 3},
    {"affinity_learned": (item("a"),), "learned_tombstones": ("d-1", "d" * 200)},
    {"memo_learned": [], "affinity_learned": [], "learned_tombstones": [], "no_group_learning": False},
    {"memo_learned": [item(at=None), item("a", at=7, edited_at=8.5, edited_by="Iris")]},
], ids=["the longest texts", "a full place", "two full places", "the longest items", "tuples", "nothing",
        "the times"])
def test_a_record_at_its_limits_is_kept(change):
    record = replace(FULL, **change)
    as_lists = {name: list(value) for name, value in change.items() if isinstance(value, tuple)}
    assert checked_record(record, LIMITS) == replace(record, **as_lists)


ONE_PLACE = "is over {} items or {} characters in one place"


@pytest.mark.parametrize("change, message", [
    ({"memo": "m" * 61}, "memo must be a text of up to 60 characters"),
    ({"memo": None}, "memo must be a text of up to 60 characters"),
    ({"affinity": "a" * 21}, "affinity must be a text of up to 20 characters"),
    ({"no_group_learning": "false"}, "no_group_learning must be True or False"),
    ({"no_group_learning": None}, "no_group_learning must be True or False"),
    ({"learned_tombstones": ["d-1", "d-2", "d-3"]}, "learned_tombstones must be a list of up to 2 digests"),
    ({"learned_tombstones": "d"}, "learned_tombstones must be a list of up to 2 digests"),
    ({"learned_tombstones": [""]}, "learned_tombstones must be a list of up to 2 digests"),
    ({"learned_tombstones": ["d" * 201]}, "learned_tombstones must be a list of up to 2 digests"),
    ({"memo_learned": [item("a"), item("b"), item("c")]}, "memo_learned " + ONE_PLACE.format(2, 12)),
    ({"memo_learned": [item("1234567"), item("123456")]}, "memo_learned " + ONE_PLACE.format(2, 12)),
    ({"memo_learned": [item("a", **GROUP_A), item("b", **GROUP_A), item("c", **GROUP_A)]},
     "memo_learned " + ONE_PLACE.format(2, 12)),
    ({"affinity_learned": [item("a", **GROUP_A), item("b", **GROUP_B), item("c")]},
     "affinity_learned holds items of more than 2 places"),
    ({"affinity_learned": [item("a", **GROUP_A), item("b", **GROUP_B), item("c", **GROUP_C)]},
     "affinity_learned holds items of more than 2 places"),
    ({"affinity_learned": [item("12345678901")]}, "affinity_learned holds an item over 10 characters"),
    ({"affinity_learned": [item("a", room="r" * 201)]},
     "affinity_learned holds an item with a field over 200 characters"),
    ({"affinity_learned": [item("a", id="i" * 201)]},
     "affinity_learned holds an item with a field over 200 characters"),
    ({"affinity_learned": [item("a"), {"text": " "}]}, "affinity_learned holds an item with no text"),
    ({"affinity_learned": {"text": "a"}}, "affinity_learned must be a list"),
    ({"affinity_learned": None}, "affinity_learned must be a list"),
    ({"affinity_learned": [item("a", at=float("nan"))]},
     "affinity_learned holds an item whose time is not a number"),
    ({"affinity_learned": [item("a", at=True)]}, "affinity_learned holds an item whose time is not a number"),
    ({"affinity_learned": [item("a", edited_at="today")]},
     "affinity_learned holds an item whose time is not a number"),
], ids=["a long memo", "no memo", "a long affinity", "a text for a switch", "none for a switch",
        "many digests", "a text for a list", "a blank digest", "a long digest", "many items",
        "many characters", "many items of a group", "a third place", "three groups", "a long item",
        "a long room", "a long id", "a blank item", "an object for a list", "none for a list", "nan",
        "a boolean time", "a text time"])
def test_a_record_over_a_limit_is_refused_by_the_part_and_the_limit(change, message):
    with pytest.raises(ValueError) as error:
        checked_record(replace(FULL, **change), LIMITS)
    assert str(error.value) == message


def test_the_ceiling_of_an_id_is_not_the_ceiling_of_a_text():
    wide = replace(LIMITS, item_chars=300, affinity_learned=ListLimits(1, 300))
    record = replace(FULL, affinity_learned=[item("t" * 250, id="i" * 200)])
    assert checked_record(record, wide) == record


def test_a_refused_text_is_not_in_the_error():
    for change in ({"memo": SECRET * 3}, {"memo_learned": [item(SECRET)]}, {"learned_tombstones": [SECRET] * 9}):
        with pytest.raises(ValueError) as error:
            checked_record(replace(FULL, **change), LIMITS)
        assert SECRET not in str(error.value)


def test_a_field_nobody_knows_is_not_stored():
    done = checked_record(replace(FULL, memo_learned=[item("late", blob="x" * 9999)]), LIMITS)
    assert done.memo_learned == [item("late")]


@pytest.mark.parametrize("value, name", [
    (LIMITS, "places"), (ListLimits(1, 1), "items"), (Unremoved("memo", "still_there"), "reason"),
    (Forgotten(HARBOR, "p-17", (), ()), "not_removed"), (seen(None), "mark"),
], ids=["the limits", "the limits of a list", "what was left", "the answer", "a reading"])
def test_a_limit_and_an_answer_cannot_be_changed_in_place(value, name):
    with pytest.raises(FrozenInstanceError):
        setattr(value, name, ())


@pytest.mark.parametrize("name", [f.name for f in fields(RecordLimits)])
def test_no_limit_can_be_switched_off(name):
    part = "items" if name.endswith("_learned") else name
    for value in (0, -1, None, True, float("inf")):
        with pytest.raises(ValueError, match=f"^{part} must be a whole number, 1 or more$"):
            replace(LIMITS, **{name: ListLimits(value, 5) if part == "items" else value})
        with pytest.raises(ValueError, match="^chars must be a whole number, 1 or more$"):
            ListLimits(5, value)


# ── forgetting ───────────────────────────────────────────────────────────────────────────────────


class Flaky(InMemoryContactRecordStore):
    """A store whose calls go wrong when told to. ``reads`` says how each look goes, in order."""

    def __init__(self, *rows, reads=(), delete=None):
        super().__init__()
        self._by_key = {(row.tenant_id, row.person_id): row for row in rows}
        self.reads, self.delete_as, self.deleted = list(reads), delete, []

    async def get(self, tenant_id, person_id):
        how = self.reads.pop(0) if self.reads else None
        if how == "fails":
            raise ConnectionError(SECRET)
        return how or await super().get(tenant_id, person_id)

    async def delete(self, tenant_id, person_id):
        self.deleted.append((tenant_id, person_id))
        if self.delete_as == "fails":
            raise TimeoutError(SECRET)
        if self.delete_as == "fails late":
            await super().delete(tenant_id, person_id)
            raise TimeoutError(SECRET)
        if isinstance(self.delete_as, ContactRecord):
            self._by_key[(tenant_id, person_id)] = self.delete_as
        elif self.delete_as != "does nothing":
            await super().delete(tenant_id, person_id)


def test_the_parts_are_every_field_that_is_kept():
    assert FORGET_PARTS == (*PARTS, RECORD) == (*PARTS, "record")
    assert UNREMOVED_REASONS == ("delete_failed", "still_there", "unconfirmed", "another_contact")


async def test_everything_about_the_person_goes_and_nothing_about_anybody_else():
    theirs = ContactRecord(ORCHARD, "p-17", memo="another company's")
    neighbour = ContactRecord(HARBOR, "p-18", memo="another person's")
    store = await kept(FULL, theirs, neighbour)
    done = await forget_person(who(FORGET), store)
    assert done == Forgotten(HARBOR, "p-17", PARTS, ()) and done.complete
    assert store._by_key == {(ORCHARD, "p-17"): theirs, (HARBOR, "p-18"): neighbour}


@pytest.mark.parametrize("row, removed", [
    (ContactRecord(HARBOR, "p-17", affinity="old maps"), ("affinity",)),
    (ContactRecord(HARBOR, "p-17", no_group_learning=True), ("no_group_learning",)),
    (ContactRecord(HARBOR, "p-17"), ()),
    (None, ()),
], ids=["one text", "the refusal", "an empty record", "no record"])
async def test_only_what_held_something_is_said_to_be_removed(row, removed):
    done = await forget_person(who(FORGET), await kept(*[row] if row else []))
    assert (done.removed, done.not_removed, done.complete) == (removed, (), True)


@pytest.mark.parametrize("store, removed, left", [
    (Flaky(FULL, delete="fails"), (), [Unremoved(p, "delete_failed", "TimeoutError") for p in PARTS]),
    (Flaky(FULL, delete="does nothing"), (), [Unremoved(p, "still_there") for p in PARTS]),
    (Flaky(FULL, delete="fails late"), (), [Unremoved(p, "unconfirmed", "TimeoutError") for p in PARTS]),
    (Flaky(delete="fails late"), (), [Unremoved(RECORD, "unconfirmed", "TimeoutError")]),
    (Flaky(FULL, reads=["fails"], delete="fails late"), (),
     [Unremoved(RECORD, "unconfirmed", "TimeoutError")]),
    (Flaky(FULL, delete=ContactRecord(HARBOR, "p-17", affinity="old maps")),
     tuple(p for p in PARTS if p != "affinity"), [Unremoved("affinity", "still_there")]),
    (Flaky(FULL, delete=ContactRecord(HARBOR, "p-17")), PARTS, [Unremoved(RECORD, "still_there")]),
    (Flaky(FULL, reads=["fails"]), (RECORD,), []),
    (Flaky(FULL, reads=["fails"], delete="does nothing"), (), [Unremoved(p, "still_there") for p in PARTS]),
    (Flaky(FULL, reads=[None, "fails"]), (), [Unremoved(p, "unconfirmed", "ConnectionError") for p in PARTS]),
    (Flaky(FULL, reads=["fails", "fails"], delete="fails"), (),
     [Unremoved(RECORD, "unconfirmed", "TimeoutError")]),
    (Flaky(FULL, reads=[None, replace(FULL, tenant_id=ORCHARD)]), (),
     [Unremoved(RECORD, "another_contact")]),
], ids=["the delete fails", "the delete does nothing", "the delete fails after it deleted",
        "the delete fails over nothing", "the delete fails and nothing was known", "one part stays",
        "an empty row stays", "cannot be read first", "cannot be read, and stays", "cannot be read after",
        "nothing works", "another record after"])
async def test_what_was_not_removed_is_said_with_its_reason(store, removed, left):
    done = await forget_person(who(FORGET), store)
    assert (done.removed, list(done.not_removed)) == (removed, left)
    assert done.complete is bool(done) is (not left)
    assert store.deleted == [(HARBOR, "p-17")]


class TwoTables:
    """The texts in one table and the learned items in another; a read starts from the texts."""

    def __init__(self, failures):
        self.texts, self.items, self.failures = {"p-17": "calls at dawn"}, {"p-17": [item("figs")]}, failures

    async def get(self, tenant_id, person_id):
        if person_id not in self.texts:
            return None
        return ContactRecord(tenant_id, person_id, memo=self.texts[person_id],
                             memo_learned=list(self.items.get(person_id, ())))

    async def delete(self, tenant_id, person_id):
        self.texts.pop(person_id, None)
        if self.failures:
            self.failures -= 1
            raise TimeoutError("the second table")
        self.items.pop(person_id, None)


async def test_a_delete_that_fails_half_way_is_never_complete():
    """The read finds nothing, and the items are still there: what was not confirmed is said, part by part,
    until a delete ends well."""
    store = TwoTables(failures=2)
    first = await forget_person(who(FORGET), store)
    assert (first.state, first.complete, bool(first), first.removed) == ("unconfirmed", False, False, ())
    assert first.not_removed == (Unremoved("memo", "unconfirmed", "TimeoutError"),
                                 Unremoved("memo_learned", "unconfirmed", "TimeoutError"))
    second = await forget_person(who(FORGET), store)
    assert (second.state, second.not_removed) == (
        "unconfirmed", (Unremoved(RECORD, "unconfirmed", "TimeoutError"),))
    assert store.items
    third = await forget_person(who(FORGET), store)
    assert (third.state, bool(third)) == ("complete", True) and not store.items


@pytest.mark.parametrize("left, state", [
    ((), "complete"),
    ((Unremoved("memo", "still_there"),), "incomplete"),
    ((Unremoved("memo", "delete_failed", "TimeoutError"),), "incomplete"),
    ((Unremoved(RECORD, "another_contact"),), "incomplete"),
    ((Unremoved("memo", "unconfirmed", "TimeoutError"),), "unconfirmed"),
], ids=["nothing left", "still there", "the delete failed", "another contact", "not confirmed"])
def test_only_a_complete_forgetting_is_true(left, state):
    done = Forgotten(HARBOR, "p-17", (), left)
    assert state in FORGET_STATES == ("complete", "incomplete", "unconfirmed")
    assert (done.state, done.complete, bool(done)) == (state, state == "complete", state == "complete")


@pytest.mark.parametrize("row", [replace(FULL, tenant_id=ORCHARD), replace(FULL, person_id="p-18")],
                         ids=["another company", "another person"])
async def test_a_store_that_answers_somebody_else_is_not_asked_to_delete(row):
    store = Flaky(FULL, reads=[row])
    done = await forget_person(who(FORGET), store)
    assert done.not_removed == (Unremoved(RECORD, "another_contact"),) and not done.complete
    assert store.deleted == [] and store._by_key == {(HARBOR, "p-17"): FULL}


async def test_a_failure_is_named_by_its_class_and_no_line_is_written(caplog):
    with caplog.at_level(logging.DEBUG):
        done = await forget_person(who(FORGET), Flaky(FULL, reads=[None, "fails"], delete="fails"))
        await forget_person(who(FORGET), Flaky(FULL))
    assert SECRET not in repr(done) and "p-17" not in repr(done)
    assert caplog.records == []


async def test_a_cancelled_forgetting_is_not_an_answer():
    class Cancelled(Flaky):
        async def delete(self, tenant_id, person_id):
            raise asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        await forget_person(who(FORGET), Cancelled(FULL))
