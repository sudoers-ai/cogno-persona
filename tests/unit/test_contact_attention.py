"""The rhythm of a relationship: days, gaps, silences that were broken, and the closed response."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timedelta

import pytest
from pydantic import ValidationError

from cogno_persona.contact.access import ContactAccess, ContactRefused
from cogno_persona.contact.attention import (
    AttentionProfile,
    AttentionProfileOut,
    ContactActivity,
    build_attention_profile,
    compute_attention,
    gaps_between,
)

HARBOR, ORCHARD = "harbor", "orchard"          # two companies
FIRST = date(2031, 3, 1)


def on(*offsets):
    return [FIRST + timedelta(days=n) for n in offsets]


def rhythm(*offsets, today, silence=10):
    return compute_attention(on(*offsets), today=on(today)[0], silence_days=silence)


def test_a_cadence_that_collapsed_reads_without_a_legend():
    result = rhythm(0, 4, 8, 12, today=61)
    assert (result.days_since_last, result.median_gap_days, result.reengagements) == (49, 4.0, 0)
    assert (result.active_days, result.first_day, result.last_day) == (4, *on(0, 12))
    assert result.longest_silence_days == 4 and result.has_activity


def test_an_appearance_that_ends_a_silence_is_one_return():
    assert rhythm(0, today=90).reengagements == 0                       # the first is never one
    assert rhythm(0, 40, today=40).reengagements == 1
    assert rhythm(0, 40, 40, 41, today=90).reengagements == 1           # the day of the return, and the next
    assert rhythm(0, 40, 80, today=400).reengagements == 2              # and not the silence of right now


@pytest.mark.parametrize("gap, returns", [(9, 0), (10, 1), (11, 1)], ids=str)
def test_the_cut_is_at_least_and_travels_with_the_count(gap, returns):
    result = rhythm(0, gap, today=gap)
    assert (result.reengagements, result.silence_days) == (returns, 10)


def test_nobody_who_never_came_is_a_failure():
    result = rhythm(today=5)
    assert result == AttentionProfile(0, None, None, None, None, None, 0, 10) and not result.has_activity


def test_one_appearance_has_no_gap():
    result = rhythm(3, today=5)
    assert (result.median_gap_days, result.longest_silence_days, result.days_since_last) == (None, None, 2)
    assert result.has_activity is True


def test_a_day_after_today_is_not_a_negative_silence():
    assert rhythm(9, today=2).days_since_last == 0


def test_repeated_and_unordered_days_change_nothing():
    assert rhythm(12, 0, 4, 4, 12, 8, today=61) == rhythm(0, 4, 8, 12, today=61)


@pytest.mark.parametrize("offsets, median", [
    ((0, 7), 7.0), ((0, 2, 9), 4.5), ((0, 2, 9, 10), 2.0), ((0, 1, 3, 9, 17), 4.0), ((0, 1, 3, 6, 12, 19), 3.0),
], ids=["one gap", "two gaps", "three gaps", "four gaps", "five gaps"])
def test_the_median_of_the_gaps(offsets, median):
    result = rhythm(*offsets, today=20)
    assert result.median_gap_days == median and isinstance(result.median_gap_days, float)


def test_the_gaps_can_be_read():
    assert gaps_between(on(0, 3, 4)) == [3, 1]
    assert gaps_between(on(0)) == gaps_between([]) == []


@pytest.mark.parametrize("silence", [0, -3, True, None, 2.5, float("nan"), float("inf")],
                         ids=["zero", "negative", "a boolean", "none", "a float", "nan", "infinity"])
def test_a_cut_that_is_not_a_number_of_days_is_refused(silence):
    with pytest.raises(ValueError, match="^silence_days must be"):
        rhythm(0, 1, today=2, silence=silence)


@pytest.mark.parametrize("days, today, name", [
    ([datetime(2031, 3, 1, 9), datetime(2031, 3, 1, 21)], FIRST, "active_days"),
    ([None], FIRST, "active_days"), (["2031-03-01"], FIRST, "active_days"),
    ([FIRST], datetime(2031, 3, 1, 9), "today"), ([FIRST], None, "today"),
], ids=["two instants of a day", "none", "a text", "an instant for today", "no today"])
def test_an_instant_is_not_a_day(days, today, name):
    with pytest.raises(ValueError, match=f"^{name} must be a date, not an instant$"):
        compute_attention(days, today=today, silence_days=10)


# ── the response ─────────────────────────────────────────────────────────────────────────────────

ACTIVITY = ContactActivity(HARBOR, "p-17", tuple(on(0, 2, 30)), 4)


def who(tenant=HARBOR, person="p-17", allowed=True):
    return ContactAccess(tenant, person, "ANALYST", lambda role, action: allowed)


def build(access=None, activity=ACTIVITY, **changed):
    options = {"today": on(33)[0], "silence_days": 10, "registered": True, "excludes": ("robot-*",),
               "is_excluded": lambda person: person.startswith("robot-"), **changed}
    return build_attention_profile(access or who(), activity, **options)


def test_the_response():
    assert build().model_dump() == {
        "identity_id": "p-17", "registered": True, "active_days": 3, "first_day": "2031-03-01",
        "last_day": "2031-03-31", "days_since_last": 3, "median_gap_days": 15.0, "longest_silence_days": 28,
        "reengagements_after_silence": 1, "silence_days": 10, "sessions": 4,
        "avg_appearances_per_session": 0.75, "excludes": ["robot-*"]}


def test_the_response_about_somebody_who_never_came():
    empty = build(activity=replace(ACTIVITY, active_days=(), sessions=0), registered=False).model_dump()
    assert (empty["registered"], empty["active_days"], empty["avg_appearances_per_session"]) == (False, 0, None)
    assert empty["first_day"] is empty["last_day"] is empty["days_since_last"] is None


def test_the_average_is_rounded():
    assert build(activity=replace(ACTIVITY, sessions=7)).avg_appearances_per_session == 0.43


@pytest.mark.parametrize("access", [who(tenant=ORCHARD), who(person="p-18")],
                         ids=["another company", "another person"])
def test_the_activity_of_somebody_else_is_refused(access):
    with pytest.raises(ContactRefused, match="^another_contact$"):
        build(access)


def test_a_role_that_may_not_read_is_refused():
    with pytest.raises(ContactRefused, match="^role_refused$"):
        build(who(allowed=False))


@pytest.mark.parametrize("answer", [True, None, 0, ""], ids=["True", "None", "zero", "empty"])
def test_only_the_literal_false_lets_an_id_through(answer):
    with pytest.raises(ContactRefused, match="^not_a_contact$"):
        build(is_excluded=lambda person: answer)


def test_a_check_of_the_id_that_fails_is_a_refusal_with_none_of_its_words():
    def breaks(person):
        raise LookupError(person)
    for check in (breaks, None):
        with pytest.raises(ContactRefused, match="^not_a_contact$") as refused:
            build(is_excluded=check)
        assert refused.value.__context__ is None


def test_an_id_that_is_no_persons_is_refused():
    robot = replace(ACTIVITY, person_id="robot-7")
    with pytest.raises(ContactRefused, match="^not_a_contact$"):
        build(who(person="robot-7"), robot)


@pytest.mark.parametrize("sessions", [-1, None, True, float("nan"), 2.5],
                         ids=["negative", "none", "a boolean", "nan", "a float"])
def test_a_count_of_sessions_that_is_not_one_is_refused(sessions):
    with pytest.raises(ValueError, match="^sessions must be"):
        build(activity=replace(ACTIVITY, sessions=sessions))


@pytest.mark.parametrize("value", [None, 1, "true"], ids=["none", "one", "a text"])
def test_only_the_literal_true_is_registered(value):
    assert build(registered=value).registered is False


def test_the_persons_id_is_in_the_response_and_in_no_repr():
    assert build().identity_id == "p-17"
    assert "p-17" not in repr(build()) + repr(ACTIVITY)


@pytest.mark.parametrize("value, name", [(ACTIVITY, "person_id"), (rhythm(0, today=1), "reengagements")],
                         ids=["the activity", "the rhythm"])
def test_what_was_read_cannot_be_changed_in_place(value, name):
    with pytest.raises(FrozenInstanceError):
        setattr(value, name, None)


def test_the_response_is_closed():
    with pytest.raises(ValidationError):
        AttentionProfileOut(**build().model_dump(), nickname="x")
