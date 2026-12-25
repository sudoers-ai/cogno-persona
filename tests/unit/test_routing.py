"""Requests for a persona by name, and the router over the selector.

The first half is a closed grammar, so its tests come in pairs: a sentence that asks, and the
nearest sentence that does not. The names are invented; the name map, the fold and the
negation-aware search are the host's and arrive as doubles (``host_text.py``).
"""

from __future__ import annotations

import re

import pytest
from host_text import fold, search_unnegated

from cogno_persona import Persona, PersonaSelector
from cogno_persona import routing
from cogno_persona.routing import ActiveAsk, PersonaRequests, PersonaRouter

HUB, GAMA, BETA, DELTA = "SECRETARY", "COORDINATOR", "BOOKKEEPER", "INTERVIEWER"

#: The shape of a host's name map: folded display names, role words and catalogue ids.
NAMES = {"alfa": HUB, "gama": GAMA, "beta": BETA, "senhor beta": BETA, "delta": DELTA,
         "secretaria": HUB, "recepcao": HUB, "financeiro": BETA,
         "coordinator": GAMA, "bookkeeper": BETA, "secretary": HUB}

READER = PersonaRequests(fold=fold, search=search_unnegated)
asked = READER.explicit_persona_request


# ── a request, and the nearest sentence that is not one ──────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("Quero falar com a Alfa, por favor.", HUB),
    ("posso falar com o Beta?", BETA),
    ("Quero falar com seu Beta", BETA),
    ("quero falar com o seu Beta", BETA),
    ("quero falar com a sua Alfa", HUB),
    ("me transfira para o Beta", BETA),
    ("me transfere para o senhor Beta", BETA),
    ("Transfira para a Gama, por favor.", GAMA),
    ("Transfere a conversa para o Beta", BETA),
    ("me encaminhe por favor para a Gama", GAMA),
    ("Perfeito. Agora me transfira de volta para a Alfa.", HUB),
    ("me transfira já para o senhor Beta", BETA),
    ("preciso da Gama, por favor", GAMA),
    ("quero a Gama", GAMA),
    ("QUERO FALAR COM A GÁMA", GAMA),
    ("talk to coordinator", GAMA),
    ("i want to speak with the bookkeeper", BETA),
    ("can i talk to your secretary?", HUB),
    ("chat with our coordinator", GAMA),
    ("please transfer me to the bookkeeper", BETA),
    ("hand me over to the bookkeeper", BETA),
    ("switch me to the coordinator", GAMA),
    ("quiero hablar con la Gama", GAMA),
])
def test_a_request_by_name_resolves_to_the_persona(text, expected):
    assert asked(text, NAMES) == expected


@pytest.mark.parametrize("text", [
    "a Alfa ajudou muito ontem, obrigado",                    # a mention
    "Alfa, que horas abre amanhã?",                           # a vocative
    "quero falar com o Omega",                                # a name nobody mapped
    "não quero falar com a Alfa",                             # negated, in every frame
    "não transfira para a Gama",
    "i don't want to talk to the coordinator",
    "me encaminha o e-mail para a Alfa",                      # an object BEFORE «para»
    "encaminhe o e-mail para a Gama",
    "encaminha pra Gama esse documento",                       # an object AFTER the name
    "passa pra Alfa o recado",
    "preciso do financeiro de outubro",                       # a role used as a common noun
    "preciso do Beta pra assinar",                           # a task FOR him
    "talk to a coordinator",                                  # any holder of the role
    "the coordinator helped me a lot yesterday",
    "qual o total das minhas despesas?",
    "",
])
def test_what_is_not_a_request_resolves_to_nobody(text):
    assert asked(text, NAMES) is None


def test_the_closed_tables_are_these():
    """Written out ONCE, so that widening a table is a line somebody reads in a diff."""
    assert routing.TRANSFER_IMPERATIVES == (("transferir", "transfira", "transfere"),
                                            ("passar", "passe", "passa"),
                                            ("encaminhar", "encaminhe", "encaminha"),
                                            ("devolver", "devolva", "devolve"))
    assert routing.RETURN_IMPERATIVES == (("voltar", "volte", "volta"),)
    assert routing.POSSESSIVES == (("o", "seu"), ("a", "sua"))
    assert routing.CONVERSATION_OBJECTS == ("a conversa", "o atendimento", "o chat", "a gente", "nos")
    assert routing.WANT_VERBS == ("quero", "queria", "gostaria de", "posso", "pode", "preciso")
    assert routing.CLAUSE_OPENERS == ("oi", "ola", "bom dia", "boa tarde", "boa noite",
                                      "ja", "agora", "por favor", "entao", "pode")
    assert routing.BARE_REQUEST_FRAMING == set(
        "oi ola bom dia boa tarde noite ja agora por favor entao pode "
        "obrigado obrigada me eu voce vc".split())
    assert routing.CONNECTOR_WORDS == {"e", "depois", "entao"}


def test_no_names_and_no_text_is_no_request():
    assert asked("quero falar com a Alfa", {}) is None
    assert asked(None, NAMES) is None                         # type: ignore[arg-type]
    assert asked("quero falar com a", {" ": HUB, "": HUB}) is None        # a blank key is no name


# ── the two grammars of the transfer verbs ───────────────────────────────────────────────

@pytest.mark.parametrize("row", routing.TRANSFER_IMPERATIVES, ids=lambda r: r[0])
@pytest.mark.parametrize("to", ["para a", "pra", "para"])
def test_every_form_of_the_table_asks_at_the_start_of_a_clause_and_after_the_clitic(row, to):
    for form in row[1:]:
        assert asked(f"{form.capitalize()} {to} Gama", NAMES) == GAMA
        assert asked(f"oi, {form} {to} Gama", NAMES) == GAMA
        assert asked(f"o senhor me {form} {to} Gama", NAMES) == GAMA


@pytest.mark.parametrize("row", routing.TRANSFER_IMPERATIVES, ids=lambda r: r[0])
def test_the_informal_form_after_a_subject_is_a_description_and_the_formal_one_is_not(row):
    _, formal, informal = row
    assert asked(f"a ligação {informal} para a Gama", NAMES) is None
    assert asked(f"o professor agora {informal} para a Gama", NAMES) is None
    assert asked(f"Delta {informal} pra Gama", NAMES) is None               # no comma: a subject
    assert asked(f"Delta, {informal} pra Gama", NAMES) == GAMA               # a vocative
    assert asked(f"o senhor {formal} para a Gama", NAMES) == GAMA


@pytest.mark.parametrize("obj", routing.CONVERSATION_OBJECTS)
def test_every_object_that_names_the_conversation_may_be_handed_over(obj):
    assert asked(f"transfira {obj} para a Gama", NAMES) == GAMA
    assert asked(f"Transfere {obj} pra Gama", NAMES) == GAMA
    assert asked("transfere a aula para a Gama", NAMES) is None            # control: a thing


# ── the way back ─────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("volta pra Alfa", HUB),
    ("Volte para a recepção", HUB),
    ("oi, volta pro Beta, por favor", BETA),
    ("Alfa, volta pra Gama", GAMA),
    ("De volta pra Alfa!", HUB),
    ("ok, de volta para a secretária", HUB),
    ("me devolve pra Alfa", HUB),
    ("volta pra Gama agora", GAMA),
])
def test_going_back_is_a_request_by_name_like_any_other(text, expected):
    assert asked(text, NAMES) == expected


@pytest.mark.parametrize("want", routing.WANT_VERBS)
def test_every_want_verb_takes_the_infinitive_of_the_way_back(want):
    assert asked(f"{want} voltar pra Alfa", NAMES) == HUB
    assert asked(f"{want} falar com a Alfa", NAMES) == HUB


@pytest.mark.parametrize("text", [
    "ela volta pra Alfa.",                                    # intransitive: any subject describes
    "espero que ela volte para a Gama.",
    "o documento veio de volta para a Alfa.",
    "volta pro financeiro do mês passado",                    # the name does not end the clause
    "quero voltar pro financeiro de outubro",
    "volta pra agenda de ontem",
    "não quero voltar pra Alfa",
])
def test_what_is_not_the_way_back(text):
    assert asked(text, NAMES) is None


# ── the name that was said ───────────────────────────────────────────────────────────────

def test_the_key_asked_by_is_told_apart_from_the_persona_it_resolves_to():
    said = READER.explicit_persona_request_name
    assert said("quero falar com o Beta", NAMES) == "beta"
    assert said("quero falar com o financeiro", NAMES) == "financeiro"
    assert said("bom dia", NAMES) is None


def test_the_longest_name_is_tried_first():
    names = {"delta": DELTA, "delta prime": BETA}
    assert asked("quero falar com a Delta Prime", names) == BETA
    assert asked("quero falar com a Delta", names) == DELTA


def test_a_name_is_matched_literally_and_never_as_a_pattern():
    names = {"d. iota": HUB}
    assert asked("quero falar com a D. Iota", names) == HUB
    assert asked("quero falar com a dna iota", names) is None


def test_both_readings_are_the_callers():
    seen: "list[tuple[int, str]]" = []

    def search(patterns, folded):
        seen.append((len(patterns), folded))
        return False

    reader = PersonaRequests(fold=lambda t: t.replace("X", "gama"), search=search)
    assert reader.explicit_persona_request("  talk to X ", {"gama": GAMA}) is None
    assert seen == [(len(routing.REQUEST_FRAMES), "talk to gama")]


# ── was the request the whole message? ───────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "Me transfira para a Alfa.",
    "Oi, me transfere pra Alfa por favor. Obrigado!",
    "Bom dia! Quero falar com a Alfa",
    "Eu quero falar com a Alfa",
    "preciso da Alfa",
    "volta pra secretária",
])
def test_bare_the_request_is_the_whole_message(text):
    assert READER.bare_persona_request(text, NAMES) is True


@pytest.mark.parametrize("text", [
    "me transfira para a Alfa, boleto",                       # ONE word is a subject
    "me passa pra Alfa que eu preciso do boleto de outubro",
    "me transfira para a Alfa hoje à tarde",
    "não quero falar com a Alfa",
    "Alfa",
    "que horas vocês abrem?",
    "",
])
def test_not_bare_a_subject_or_no_request(text):
    assert READER.bare_persona_request(text, NAMES) is False


def test_the_framing_inherits_every_word_that_may_open_a_clause():
    for phrase in routing.CLAUSE_OPENERS:
        assert set(phrase.split()) <= routing.BARE_REQUEST_FRAMING, phrase


# ── what is left once the request is taken out ───────────────────────────────────────────

@pytest.mark.parametrize("text, rest", [
    ("Transfira para a Alfa e peça o Relatório de Março", "e peça o Relatório de Março"),
    ("Oi, me transfira para a Alfa: preciso  do   boleto", "Oi, : preciso do boleto"),
    ("me transfira para a Alfa", ""),
    # each ORIGINAL character is folded alone: one that folds to two still cuts where it stood
    ("ﬁm? transfira para a Alfa", None),
    ("Transfira para a Alfa, ﬁnanças do mês", "ﬁnanças do mês"),
])
def test_the_opening_request_is_cut_and_the_rest_is_the_contacts_own_text(text, rest):
    assert READER.persona_request_removed(text, NAMES) == rest


def test_a_later_match_about_a_namesake_is_not_cut():
    assert READER.persona_request_removed(
        "Transfira para a Gama e diga que a vizinha quer falar com a Gama do terceiro andar", NAMES
    ) == "e diga que a vizinha quer falar com a Gama do terceiro andar"
    # …and a message whose only match does not open it is left alone
    assert READER.persona_request_removed(
        "A vizinha Gama pediu para falar com a Gama amanhã", NAMES) is None


def test_the_caller_may_add_framing_words():
    text = "depois, transfira para a Alfa e veja o boleto"
    assert READER.persona_request_removed(text, NAMES) is None
    assert READER.persona_request_removed(text, NAMES, framing={"depois"}) == \
        "depois, e veja o boleto"
    assert READER.persona_request_removed("não transfira para a Alfa", NAMES) is None


# ── the request for whoever is already answering ─────────────────────────────────────────

@pytest.mark.parametrize("text, rest", [
    ("Transfira para a Gama", ""),
    ("e então, transfira para a Gama", ""),                    # only connectors are left
    ("Transfira para a Gama e peça a ela para trazer as fotos da viagem",
     "trazer as fotos da viagem"),
    ("Transfira para a Gama. Depois, e diga a ela que o Boleto chegou", "o Boleto chegou"),
    ("Transfira para a Gama e então veja a turma", "veja a turma"),
    ("Transfira para a Gama, depois veja a turma", "veja a turma"),
    ("Transfira para a Gama e depois, pergunte a ela se a turma veio", "a turma veio"),
    ("Transfira para a Gama. Entao diga pra ela que sim", "sim"),
    ("Transfira para a Gama e veja a turma", "veja a turma"),
    ("Transfira para a Gama e diga que a vizinha quer falar com a Gama do terceiro andar",
     "diga que a vizinha quer falar com a Gama do terceiro andar"),
])
def test_a_request_for_the_active_persona_leaves_its_rest(text, rest):
    assert READER.asked_for_the_active(text, NAMES, " coordinator ") == ActiveAsk(GAMA, rest)


@pytest.mark.parametrize("text, active", [
    ("Transfira para o Beta", GAMA),                          # somebody else: routing's
    ("não transfira para a Gama", GAMA),
    ("bom dia", GAMA),
    ("", GAMA),
    ("Transfira para a Gama", None),
    ("Transfira para a Gama", " "),
    ("Fala com a Gama: a vizinha pediu para falar com a Gama amanhã", GAMA),   # it does not open it
])
def test_what_is_not_a_request_for_the_active_persona(text, active):
    assert READER.asked_for_the_active(text, NAMES, active) is None


# ── a display name said, with no request at all ──────────────────────────────────────────

ROSTER = [(HUB, "Alfa Prime"), (GAMA, "Gama"), (BETA, "Senhor Beta", "extra"), (GAMA, "Gama")]
OWNED = {"alfa prime": HUB, "alfa": HUB, "prime": HUB, "gama": GAMA, "beta": BETA,
         "financeiro": BETA, "secretary": HUB}


@pytest.mark.parametrize("text, expected", [
    ("Gama, me manda a lista", (GAMA,)),
    ("a ALFA e a Gámá sabem", (HUB, GAMA)),                     # row order, each once
    ("GAMA e Alfa Prime", (HUB, GAMA)),
    ("o Beta já viu?", (BETA,)),
    ("ligou o senhor", ()),                                   # a word the map gave to nobody
    ("Amálgama e Alfabeto", ()),                                 # whole words only
    ("", ()),
])
def test_the_display_names_a_text_carries(text, expected):
    assert READER.display_names_said(text, OWNED, ROSTER) == expected


def test_a_role_word_or_an_id_names_a_position_and_not_a_person():
    said = READER.display_names_said
    rows = [(BETA, "Financeiro"), (HUB, "Secretary")]
    assert said("fala com o financeiro", OWNED, rows, roles=["Financeiro", None]) == ()
    assert said("fala com o financeiro", OWNED, rows) == (BETA,)          # control: no role table
    assert said("ask the secretary", OWNED, rows) == ()                    # the id itself


def test_rows_that_carry_no_name_are_skipped():
    rows = [(), ("X",), ("", "Gama"), (GAMA, None), (GAMA, "Gama")]
    assert READER.display_names_said("Gama", OWNED, rows) == (GAMA,)
    assert READER.display_names_said("Gama", {}, rows) == ()
    assert READER.display_names_said("Gama", OWNED, None) == ()            # type: ignore[arg-type]


# ── the fragments a host builds its own frames from ──────────────────────────────────────

def test_an_alternation_never_lets_a_prefix_shadow_a_longer_word():
    assert routing.alternation(["ja", "a.bc", "jaz", "ja"]) == "a\\.bc|jaz|ja"


def test_a_clause_starts_at_the_text_or_after_punctuation_and_never_after_a_subject():
    frame = re.compile(routing.CLAUSE_START + "manda")
    assert frame.search("oi, agora manda") and frame.search("certo. manda")
    assert not frame.search("ela manda") and not frame.search("ela agora manda")


# ── the router over the selector ─────────────────────────────────────────────────────────

def _router(embedder, personas, **kw) -> PersonaRouter:
    return PersonaRouter(PersonaSelector(embedder, **kw), personas, base_persona_id="SECRETARY")


async def test_the_router_picks_the_specialist_and_falls_back_to_the_base(embedder, personas):
    router = _router(embedder, personas)
    assert await router.route("my dog needs a vet") == "VETERINARY"
    assert await router.route("an off-topic question") == "SECRETARY"
    assert await router.route("dog") == "SECRETARY"                        # too short to route
    assert await router.route("my dog needs a vet", intent_class="SOCIAL") == "SECRETARY"


async def test_the_active_persona_holds_on_a_weak_signal_and_yields_to_a_clear_one(embedder, personas):
    router = _router(embedder, personas, inertia_boost=0.30)
    assert await router.route("one more question", current_persona_id="BOOKKEEPER") == "BOOKKEEPER"
    assert await router.route("one more question", current_persona_id="BOOKKEEPER",
                              correction_decay=1) == "SECRETARY"
    assert await router.route("my dog needs a vet", current_persona_id="BOOKKEEPER") == "VETERINARY"


async def test_an_identitys_allowance_bounds_the_router(embedder, personas):
    router = _router(embedder, personas)
    assert await router.route("pay the invoice", restrict_to={"SECRETARY", "VETERINARY"}) == "SECRETARY"


async def test_the_router_hands_its_reranker_to_the_selector(embedder, personas):
    class Last:
        async def rerank(self, query, documents):
            return list(range(len(documents)))

    both = personas + [Persona(persona_id="GROOMER", description="dog and cat grooming")]
    router = PersonaRouter(PersonaSelector(embedder), both, base_persona_id="SECRETARY", reranker=Last())
    assert await router.route("my dog needs a vet") == "GROOMER"


def test_the_router_is_not_built_without_a_candidate_or_without_a_base(embedder, personas):
    selector = PersonaSelector(embedder)
    with pytest.raises(ValueError, match="at least one"):
        PersonaRouter(selector, [], base_persona_id="SECRETARY")
    with pytest.raises(TypeError, match="base_persona_id"):
        PersonaRouter(selector, personas)                     # type: ignore[call-arg]
    for blank in ("", " ", None):
        with pytest.raises(ValueError, match="base persona"):
            PersonaRouter(selector, personas, base_persona_id=blank)          # type: ignore[arg-type]


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("base", ["SECRETARY", "BOOKKEEPER", "VETERINARY"])
async def test_what_no_candidate_claims_goes_to_the_base_wherever_it_is_in_the_list(
        embedder, personas, base, order):
    candidates = personas[::order]
    router = PersonaRouter(PersonaSelector(embedder), candidates, base_persona_id=base)
    assert router.base_persona_id == base and router.personas == tuple(candidates)
    assert await router.route("dog") == base                                   # too short to route
    assert await router.route("an off-topic question") == base


async def test_a_base_that_is_no_candidate_still_receives_the_rest(embedder, personas):
    router = PersonaRouter(PersonaSelector(embedder), personas[1:], base_persona_id="FRONT")
    assert "FRONT" not in {p.persona_id for p in router.personas}
    assert await router.route("an off-topic question") == "FRONT"
