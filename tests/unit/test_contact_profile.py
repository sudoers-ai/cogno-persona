"""How a person writes, as closed values: each mark, the sample rule, and nothing of what they said."""

from __future__ import annotations

import random
import re
import traceback
from dataclasses import FrozenInstanceError, fields, replace
from datetime import datetime, timedelta, timezone
from enum import Enum

import pytest
from host_text import fold

from cogno_persona.contact import profile as cp
from cogno_persona.contact.access import ContactAccess, ContactRefused
from cogno_persona.contact.profile import (
    PORTUGUESE_MARKS,
    TRAIT_OF,
    Asking,
    ContactProfile,
    Formality,
    GroupRole,
    HostFunctionError,
    Medium,
    Period,
    ProfileRules,
    Size,
    Tone,
    WrittenMessage,
    profile_of,
    suggest_trait,
)

HARBOR, ORCHARD = "harbor", "orchard"          # two companies
RULES = ProfileRules(min_messages=6, suggest_tenths=8, short_max_words=4, medium_max_words=9,
                     context_min_words=5, marks=PORTUGUESE_MARKS, fold=fold, traits=TRAIT_OF)
UTC = timezone.utc
ALL = {f.name for f in fields(ContactProfile)}


def who(tenant=HARBOR, person="p-17", allowed=True):
    return ContactAccess(tenant, person, "ANALYST", lambda role, action: allowed)


def said(text, times=6, tenant=HARBOR, person="p-17", **more):
    return [WrittenMessage(tenant, person, text, **more)] * times


def profile(messages, **changed):
    return profile_of(who(), messages, **{"tz": UTC, "rules": RULES, **changed})


def field(name, messages, **changed):
    return getattr(profile(messages, **changed), name)


def test_the_closed_words_are_the_ones_a_host_stores():
    assert {kind.__name__: [value.value for value in kind]
            for kind in (Size, Formality, Tone, Asking, Period, Medium, GroupRole)} == {
        "Size": ["short", "medium", "long"], "Formality": ["formal", "casual", "neutral"],
        "Tone": ["warm", "humorous", "neutral"], "Asking": ["direct", "context"],
        "Period": ["dawn", "morning", "afternoon", "evening"], "Medium": ["text", "audio"],
        "GroupRole": ["asks", "answers", "starts", "reads"]}


# ── each field, over messages that all say the same ──────────────────────────────────────────────


@pytest.mark.parametrize("name, text, value", [
    ("size", "um dois três quatro", Size.SHORT),
    ("size", "um dois três quatro cinco", Size.MEDIUM),
    ("size", "um " * 9, Size.MEDIUM),
    ("size", "um " * 10, Size.LONG),
    ("formality", "Prezada equipe, segue o mapa", Formality.FORMAL),
    ("formality", "AGRADEÇO a atenção", Formality.FORMAL),
    ("formality", "blz, vlw", Formality.CASUAL),
    ("formality", "kk chegou", Formality.CASUAL),
    ("formality", "chegou o barco", Formality.NEUTRAL),
    ("formality", "Prezado, blz?", Formality.NEUTRAL),
    ("tone", "o barco virou kkk", Tone.HUMOROUS),
    ("tone", "o barco virou 😂", Tone.HUMOROUS),
    ("tone", "obrigado, hahaha", Tone.HUMOROUS),
    ("tone", "Boa noite, equipe", Tone.WARM),
    ("tone", "chegou 🙏", Tone.WARM),
    ("tone", "o barco virou kk", Tone.NEUTRAL),
    ("asking", "quero o mapa do porto", Asking.DIRECT),
    ("asking", "Bom dia, tudo bem? Quero o mapa", Asking.DIRECT),
    ("asking", "o mapa do porto chegou?", Asking.DIRECT),
    ("asking", "ontem fomos ao porto velho e quero o mapa", Asking.CONTEXT),
    ("asking", "Ontem fomos ao porto velho. Chegou o mapa?", Asking.CONTEXT),
    ("asking", "ontem fomos ao porto. Quero o mapa", Asking.DIRECT),
    ("asking", "ontem fomos ao porto. Eu quero o mapa", Asking.CONTEXT),
    ("asking", "Fomos ao porto velho. Chegou o mapa?", Asking.DIRECT),
    ("asking", "ontem fomos ao porto", None),
    ("asking", "oi! ??", None),
], ids=str)
def test_the_value_of_each_written_field(name, text, value):
    assert field(name, said(text)) is value


def test_the_words_a_greeting_stood_between_are_not_read_as_one_request():
    """A greeting leaves its place empty: "me" and "fala" on its two sides are not "me fala"."""
    assert field("asking", said("me oi fala do mapa")) is None
    assert field("asking", said("oi me fala do mapa")) is Asking.DIRECT


@pytest.mark.parametrize("hour, value", [
    (0, Period.DAWN), (5, Period.DAWN), (6, Period.MORNING), (11, Period.MORNING), (12, Period.AFTERNOON),
    (17, Period.AFTERNOON), (18, Period.EVENING), (23, Period.EVENING),
], ids=str)
def test_the_period_is_the_contacts(hour, value):
    at = datetime(2031, 5, 4, hour, 59, tzinfo=UTC).timestamp()
    assert field("period", said("chegou", at=at)) is value


def test_one_instant_is_another_period_somewhere_else():
    noon = datetime(2031, 5, 4, 12, tzinfo=UTC).timestamp()
    assert field("period", said("chegou", at=noon), tz=timezone(timedelta(hours=-9))) is Period.DAWN


@pytest.mark.parametrize("at", [None, float("nan"), float("inf"), 1e30, True, "noon"],
                         ids=["none", "nan", "infinity", "a far year", "a boolean", "a text"])
def test_what_is_not_an_instant_is_not_measured(at):
    result = profile(said("chegou", at=at))
    assert result.period is None and result.size is Size.SHORT


def test_a_transcript_says_the_medium_and_the_period_and_nothing_of_the_writing():
    result = profile(said("Prezado, quero o mapa kkk", audio=True, at=0.0))
    assert result == ContactProfile(period=Period.DAWN, medium=Medium.AUDIO)
    assert field("medium", said("chegou")) is Medium.TEXT


@pytest.mark.parametrize("text, is_reply, value", [
    ("chegou?", None, GroupRole.ASKS), ("chegou?", True, GroupRole.ASKS), ("chegou", True, GroupRole.ANSWERS),
    ("chegou", False, GroupRole.STARTS), ("chegou", None, None),
], ids=["asks", "asks in a reply", "answers", "starts", "not kept"])
def test_the_role_in_a_group(text, is_reply, value):
    assert field("group_role", said(text, group=True, is_reply=is_reply)) is value
    assert field("group_role", said(text, is_reply=is_reply)) is None


def test_who_only_reads_needs_a_room_that_spoke():
    silent = said("chegou")
    assert field("group_role", silent) is None
    assert field("group_role", silent, room_messages=5) is None
    assert field("group_role", silent, room_messages=6) is GroupRole.READS
    assert field("group_role", silent + said("chegou", 1, group=True), room_messages=6) is None
    assert field("group_role", silent, rules=replace(RULES, min_messages=1)) is None


@pytest.mark.parametrize("count", [-1, None, True, float("inf"), "9"],
                         ids=["negative", "none", "a boolean", "infinity", "digits"])
def test_a_count_of_the_room_that_is_not_one_is_refused(count):
    with pytest.raises(ValueError, match="^room_messages must be"):
        profile([], room_messages=count)


# ── the sample ───────────────────────────────────────────────────────────────────────────────────


def test_one_message_below_the_minimum_is_an_empty_profile():
    assert profile(said("chegou", 5, at=0.0, group=True, is_reply=True)) == ContactProfile()
    full = profile(said("quero o mapa", 6, at=0.0, group=True, is_reply=True))
    assert {name for name in ALL if getattr(full, name) is not None} == ALL


def test_the_minimum_counts_the_messages_that_speak_about_the_field():
    few = profile(said("quero o mapa", 5) + said("chegou", 5))
    assert (few.asking, few.size) == (None, Size.SHORT)
    enough = profile(said("quero o mapa", 6, at=0.0) + said("chegou", 7))
    assert (enough.asking, enough.period) == (Asking.DIRECT, Period.DAWN)


def test_half_is_not_most():
    assert field("medium", said("chegou", 5) + said("chegou", 5, audio=True)) is None
    assert field("medium", said("chegou", 6) + said("chegou", 5, audio=True)) is Medium.TEXT


def test_the_order_of_the_messages_says_nothing():
    messages = (said("Prezado, quero o mapa", 9, at=3600.0) + said("blz", 4, audio=True)
                + said("ontem fomos ao porto velho e quero o mapa do lugar inteiro", 3, group=True))
    straight = profile(messages), suggest_trait(who(), messages, rules=RULES)
    shuffled = random.Random(5).sample(messages, len(messages))
    assert (profile(shuffled), suggest_trait(who(), shuffled, rules=RULES)) == straight


@pytest.mark.parametrize("text", ["", "   ", None, 5], ids=["empty", "blank", "none", "a number"])
def test_a_message_with_no_text_counts_nowhere(text):
    assert profile(said(text, 20, at=0.0, group=True)) == ContactProfile()


# ── whose messages ───────────────────────────────────────────────────────────────────────────────


def test_nobody_elses_messages_count():
    mine = said("quero o mapa", 6)
    others = said("Prezado, " + "um " * 20, 30, person="p-18") + said("kkkk " * 9, 30, tenant=ORCHARD)
    assert profile(mine + others) == profile(mine)
    assert suggest_trait(who(), mine + others, rules=RULES) == suggest_trait(who(), mine, rules=RULES)
    assert profile(others) == ContactProfile() and suggest_trait(who(), others, rules=RULES) == ""


@pytest.mark.parametrize("ask", [lambda a: profile_of(a, said("oi"), tz=UTC, rules=RULES),
                                 lambda a: suggest_trait(a, said("oi"), rules=RULES)],
                         ids=["the profile", "the trait"])
def test_a_role_that_may_not_read_is_refused(ask):
    with pytest.raises(ContactRefused, match="^role_refused$"):
        ask(who(allowed=False))


@pytest.mark.parametrize("ask", [lambda m, r: profile_of(who(), m, tz=UTC, rules=r),
                                 lambda m, r: suggest_trait(who(), m, rules=r)], ids=["a profile", "a trait"])
def test_what_the_fold_raises_is_named_by_its_class_alone(ask):
    """The error of a fold quotes what it could not read, and here that is what a person wrote."""
    def breaks(text):
        raise LookupError(text)
    with pytest.raises(HostFunctionError) as error:
        ask(said("o farol fica atrás do porto"), replace(RULES, fold=breaks))
    assert str(error.value) == "fold raised LookupError"
    assert error.value.__context__ is None and error.value.__cause__ is None
    assert "farol" not in "".join(traceback.format_exception(error.type, error.value, None))


def test_no_word_of_theirs_comes_out():
    messages = said("Prezado, quero o segredo do farol", 8, at=0.0)
    result = profile(messages)
    assert all(value is None or isinstance(value, Enum) for value in vars(result).values())
    assert "farol" not in repr(result) + repr(messages[0]) and "p-17" not in repr(messages[0])


# ── the trait ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text, trait", [
    ("chegou", "concise"),
    ("um " * 10, "detailed"),
    ("quero ver o mapa do porto velho", "direct"),
    ("Prezada equipe, segue o mapa novo", "formal"),
    ("mano, chegou o mapa novo aqui", "casual"),
    ("chegou o mapa novo aqui, querida", "warm"),
    ("chegou o mapa novo aqui hahaha", "humorous"),
    ("chegou o mapa novo do porto", ""),
], ids=["concise", "detailed", "direct", "formal", "casual", "warm", "humorous", "none"])
def test_what_the_messages_suggest(text, trait):
    assert suggest_trait(who(), said(text), rules=RULES) == trait


def test_the_share_that_suggests_is_a_line():
    warm, plain = "chegou o mapa novo aqui, querida", "chegou o mapa novo do porto"
    assert suggest_trait(who(), said(warm, 8) + said(plain, 2), rules=RULES) == "warm"
    assert suggest_trait(who(), said(warm, 7) + said(plain, 2), rules=RULES) == ""
    assert suggest_trait(who(), said(warm, 5), rules=RULES) == ""


def test_the_largest_share_wins_and_the_table_settles_a_tie():
    both = "Prezada, chegou o mapa novo aqui, querida"             # formal and warm
    warm = "chegou o mapa novo aqui, querida"
    assert suggest_trait(who(), said(both, 9) + said(warm, 1), rules=RULES) == "warm"
    assert suggest_trait(who(), said(both, 10), rules=RULES) == "formal"
    turned = replace(RULES, traits=tuple(reversed(TRAIT_OF)))
    assert suggest_trait(who(), said(both, 10), rules=turned) == "warm"


def test_a_value_the_table_does_not_have_suggests_nothing():
    assert suggest_trait(who(), said("chegou"), rules=replace(RULES, traits=((Tone.WARM, "warm"),))) == ""


def test_a_value_of_one_field_is_not_the_same_word_of_another():
    table = replace(RULES, traits=((Tone.NEUTRAL, "plain"),))
    assert suggest_trait(who(), said("chegou"), rules=table) == "plain"
    assert suggest_trait(who(), said("chegou hahaha"), rules=table) == ""     # its formality is "neutral"


def test_the_periods_and_the_mediums_suggest_nothing():
    table = tuple((value, value.value) for value in (*Period, *Medium, *GroupRole))
    assert suggest_trait(who(), said("chegou", at=0.0), rules=replace(RULES, traits=table)) == "text"
    assert not {kind for kind, _ in TRAIT_OF} & {*Period, *Medium, *GroupRole}


# ── the rules ────────────────────────────────────────────────────────────────────────────────────


PAIRS = "traits must pair a value of a field with the name of its trait"


@pytest.mark.parametrize("name, value, message", [
    ("min_messages", 0, "min_messages must be a whole number, 1 or more"),
    ("min_messages", None, "min_messages must be a whole number, 1 or more"),
    ("suggest_tenths", 0, "suggest_tenths must be a whole number, 1 or more"),
    ("suggest_tenths", 11, "suggest_tenths must be 10 or less"),
    ("short_max_words", 0, "short_max_words must be a whole number, 1 or more"),
    ("medium_max_words", 4, "medium_max_words must be a whole number, 5 or more"),
    ("medium_max_words", 7.5, "medium_max_words must be a whole number, 5 or more"),
    ("context_min_words", 0, "context_min_words must be a whole number, 1 or more"),
    ("traits", ((Tone.WARM, ""),), PAIRS), ("traits", ((Tone.WARM, None),), PAIRS),
    ("traits", ((None, "warm"),), PAIRS), ("traits", (("warm", "warm"),), PAIRS),
], ids=["no minimum", "none for a minimum", "no share", "more than the whole", "nothing is short",
        "nothing is medium", "a float", "no context", "a blank trait", "none for a trait", "none for a value",
        "a text for a value"])
def test_a_rule_that_is_not_one_is_refused(name, value, message):
    with pytest.raises(ValueError, match=f"^{message}$"):
        replace(RULES, **{name: value})


@pytest.mark.parametrize("value, name", [
    (RULES, "min_messages"), (PORTUGUESE_MARKS, "formal"), (ContactProfile(), "size"),
    (said("oi", 1)[0], "person_id"),
], ids=["the rules", "the marks", "a profile", "a message"])
def test_what_was_read_cannot_be_changed_in_place(value, name):
    with pytest.raises(FrozenInstanceError):
        setattr(value, name, None)


def test_the_smallest_rules_are_rules():
    replace(RULES, suggest_tenths=10, medium_max_words=5, min_messages=1)


def test_a_repr_of_the_rules_is_the_same_in_every_process():
    assert "function" not in repr(RULES)


def test_the_numbers_have_no_default():
    with pytest.raises(TypeError):
        ProfileRules()


@pytest.mark.parametrize("name, marked, clean", [
    ("formal", "peco por gentileza", "por acaso"), ("casual", "e ai", "elas"),
    ("humorous", "rsrs", "kk"), ("warm", "abraco", "braco"), ("greeting", "oiii, ", "coisa"),
    ("request", "me passa", "passado"),
], ids=["formal", "casual", "humorous", "warm", "greeting", "request"])
def test_the_portuguese_marks_are_whole_words_over_folded_text(name, marked, clean):
    pattern = getattr(PORTUGUESE_MARKS, name)
    assert pattern.search(marked) and not pattern.search(clean)


def test_another_language_is_another_table():
    english = replace(PORTUGUESE_MARKS, formal=re.compile(r"\bregards\b"))
    assert field("formality", said("best regards")) is Formality.NEUTRAL
    assert field("formality", said("best regards"), rules=replace(RULES, marks=english)) is Formality.FORMAL


def test_every_field_of_the_profile_has_its_sample():
    assert set(cp._labels(who(), [], RULES)) == ALL
