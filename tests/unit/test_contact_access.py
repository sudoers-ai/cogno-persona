"""Whose data a call is about, and who asks: every doubt is a refusal, and a refusal names no id."""

from __future__ import annotations

import traceback
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from cogno_persona.contact._checks import whole
from cogno_persona.contact.access import ACTIONS, FORGET, READ, REFUSALS, WRITE, ContactAccess, ContactRefused

HARBOR, ORCHARD = "harbor", "orchard"          # two companies
SECRET = "the-heron-sleeps"


def access(role="CLERK", allows=lambda role, action: True, tenant=HARBOR, person="p-17"):
    return ContactAccess(tenant, person, role, allows)


@pytest.mark.parametrize("action", ACTIONS)
def test_a_role_the_host_allows_goes_through(action):
    asked = []
    access(allows=lambda *question: asked.append(question) or True).require(action)
    assert asked == [("CLERK", action)]


@pytest.mark.parametrize("tenant, person, reason", [
    ("", "p-17", "no_company"),
    ("   ", "p-17", "no_company"),
    (None, "p-17", "no_company"),
    (HARBOR, "", "no_person"),
    (HARBOR, "\t", "no_person"),
    (HARBOR, None, "no_person"),
    (HARBOR, 17, "no_person"),
], ids=["empty company", "blank company", "no company", "empty person", "blank person", "no person",
        "a number"])
def test_a_company_and_a_person_are_required(tenant, person, reason):
    with pytest.raises(ContactRefused) as refused:
        access(tenant=tenant, person=person)
    assert refused.value.reason == reason


@pytest.mark.parametrize("answer", [False, None, 0, 1, "yes", "True", [True]],
                         ids=["False", "None", "zero", "one", "yes", "the text True", "a list"])
def test_only_the_literal_true_is_a_yes(answer):
    with pytest.raises(ContactRefused, match="^role_refused$"):
        access(allows=lambda role, action: answer).require(READ)


def test_a_check_that_is_a_coroutine_is_not_a_yes():
    class Later:
        def __await__(self):
            yield
    with pytest.raises(ContactRefused, match="^role_refused$"):
        access(allows=lambda role, action: Later()).require(READ)


@pytest.mark.parametrize("role", ["", "  ", None, 3], ids=["empty", "blank", "none", "a number"])
def test_a_role_with_no_name_is_refused_before_it_is_asked(role):
    asked = []
    with pytest.raises(ContactRefused, match="^role_refused$"):
        access(role=role, allows=lambda *question: asked.append(question) or True).require(READ)
    assert asked == []


def test_an_action_nobody_declared_is_refused_whatever_the_check_says():
    with pytest.raises(ContactRefused, match="^role_refused$"):
        access().require("export")


@pytest.mark.parametrize("check", [None, "yes", lambda role, action: {}[SECRET]],
                         ids=["no check", "a text", "a check that raises"])
def test_a_check_that_fails_refuses_and_its_error_goes_nowhere(check):
    with pytest.raises(ContactRefused) as refused:
        access(allows=check).require(WRITE)
    assert refused.value.reason == "role_check_failed"
    assert refused.value.__context__ is None and refused.value.__cause__ is None
    assert SECRET not in "".join(traceback.format_exception(refused.type, refused.value, None))


def test_the_role_is_asked_again_on_every_call():
    answers = iter([True, False])
    one = access(allows=lambda role, action: next(answers))
    one.require(READ)
    with pytest.raises(ContactRefused):
        one.require(READ)


def test_a_role_may_read_and_not_forget():
    reader = access(allows=lambda role, action: action == READ)
    reader.require(READ)
    for action in (WRITE, FORGET):
        with pytest.raises(ContactRefused):
            reader.require(action)


@pytest.mark.parametrize("row, mine", [
    (SimpleNamespace(tenant_id=HARBOR, person_id="p-17"), True),
    (SimpleNamespace(tenant_id=ORCHARD, person_id="p-17"), False),
    (SimpleNamespace(tenant_id=HARBOR, person_id="p-18"), False),
    (SimpleNamespace(tenant_id="Harbor", person_id="p-17"), False),
    (SimpleNamespace(tenant_id=HARBOR, person_id=" p-17"), False),
    (SimpleNamespace(tenant_id=HARBOR), False),
    (None, False),
], ids=["the same", "another company", "another person", "other capitals", "a space", "no person", "no row"])
def test_a_row_is_owned_by_an_exact_pair(row, mine):
    assert access().owns(row) is mine


def test_the_persons_id_is_not_in_a_repr():
    assert repr(access()) == "ContactAccess(tenant_id='harbor', role='CLERK')"


def test_whom_it_is_about_cannot_be_changed_in_place():
    with pytest.raises(FrozenInstanceError):
        access().person_id = "p-18"


def test_the_words_a_host_writes_its_rule_with():
    assert ACTIONS == ("read", "write", "forget") == (READ, WRITE, FORGET)


def test_a_refusal_says_its_reason_however_it_was_raised():
    for refused in (ContactRefused("no_person"), ContactRefused(reason="no_person")):
        assert (str(refused), refused.args, refused.reason) == ("no_person", ("no_person",), "no_person")


def test_every_reason_of_a_refusal_is_listed():
    assert REFUSALS == ("no_company", "no_person", "role_refused", "role_check_failed",
                        "another_contact", "not_a_contact", "no_room")


@pytest.mark.parametrize("value", [0, -1, True, 2.0, float("nan"), float("inf"), "3", None],
                         ids=["zero", "negative", "a boolean", "a float", "nan", "infinity", "digits",
                              "none"])
def test_a_number_that_is_not_a_whole_one_is_refused_by_its_name(value):
    with pytest.raises(ValueError, match="^depth must be a whole number, 1 or more$"):
        whole(value, "depth")


def test_a_whole_number_comes_back():
    assert (whole(1, "depth"), whole(0, "depth", least=0), whole(10 ** 40, "depth")) == (1, 0, 10 ** 40)
