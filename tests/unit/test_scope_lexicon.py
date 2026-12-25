"""The scope lexicon: a deployment's vocabulary against a message, with an invented deployment.

A false BLOCK refuses a customer and a false skip costs one pipeline run, so most of these come in
pairs: what must hit, and the nearest sentence that must not.
"""

from __future__ import annotations

import pytest
from host_text import fold

from cogno_persona import SkillInfo
from cogno_persona.scope_lexicon import NAME_STOPWORDS, ScopeLexicon, typo_hit

PATTERNS = {
    "school": ("aula", "turma", "professor", "grade", "nota", "horari", "chamada", "prova "),
    "ledger": ("lancament", "gasto", "saldo", "entrada", "saida"),
}
CATALOG = [
    SkillInfo(id="register_pet", name="Cadastro de Animal", is_default=True),
    SkillInfo(id="list_magazine", name="Listar Revista", is_default=True),
    SkillInfo(id="pets", name="Animal", is_default=True),
    SkillInfo(id="how_to", name="O que é um Animal", is_default=True),
]
LEXICON = ScopeLexicon(fold=fold, patterns=PATTERNS, weak_terms={"ledger": ("entrada", "saida")},
                       anchor=r"r\$|\breais\b", catalog=CATALOG)


# ── the vocabulary of a module ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, modules", [
    ("apaga o lançamento da padaria", ["ledger"]),
    ("APAGA O LANÇAMENTO DA PADARIA", ["ledger"]),           # accents and case
    ("quando é a próxima aula?", ["ledger", "school"]),       # any of the modules
    ("a saída do prédio é pela direita", ["ledger"]),         # a weak word skips a COST gate
])
def test_the_vocabulary_of_a_module_skips_the_guard(text, modules):
    assert LEXICON.skip_scope_for_domain(text, modules) is True


@pytest.mark.parametrize("text, modules", [
    ("qual a capital da França?", ["ledger", "school"]),
    ("apaga o lançamento da padaria", ["school"]),           # somebody else's vocabulary
    ("apaga o lançamento da padaria", []),
    ("apaga o lançamento da padaria", ["no_such_module"]),
    ("", ["ledger"]),
    (None, ["ledger"]),
])
def test_nothing_else_does(text, modules):
    assert LEXICON.skip_scope_for_domain(text, modules) is False


def test_the_tables_are_read_at_each_call_and_not_copied():
    patterns = {"ledger": ("saldo",)}
    lexicon = ScopeLexicon(fold=fold, patterns=patterns)
    assert not lexicon.skip_scope_for_domain("quero o extrato", ["ledger"])
    patterns["ledger"] = ("extrato",)
    assert lexicon.skip_scope_for_domain("quero o extrato", ["ledger"])


# ── the tolerant pass: two typos, and nothing that collides with a real word ─────────────

@pytest.mark.parametrize("text", [
    "quais as auas de hoje?",                                 # aula, an internal letter dropped
    "qual a trma de hoje?",                                   # turma, dropped
    "quero ver a grde de amanhã",                             # grade, dropped
    "qual a tumra de hoje?",                                  # turma, two letters swapped
    "chama a profssora",                                      # professor, with a tail
    "um barulho horrível",                                    # the declared collision with «horari»
])
def test_a_missing_internal_letter_or_a_swap_still_skips(text):
    assert LEXICON.skip_scope_for_domain(text, ["school"]) is True


@pytest.mark.parametrize("text", [
    "me conta uma nova pergunta",                             # nova ~ nota: a substitution
    "um problema grave no carro",                             # grave ~ grade
    "vi uma aura estranha",                                   # aura ~ aula
    "um grande abraço",                                       # grande ~ grade: an extra letter
    "alguma notícia?",                                        # nota without its LAST letter
    "uma ulaa",                                               # aula without its FIRST letter
    "tem uma sala ali",                                       # another first letter
    "no sul",                                                 # shorter than a stem can match
    "a prvoa de ontem",                                       # a stem with a space is excluded
])
def test_a_real_word_or_another_kind_of_edit_does_not(text):
    assert LEXICON.skip_scope_for_domain(text, ["school"]) is False


def test_typo_hit_is_the_sweep_a_deployment_runs_over_its_own_corpus():
    corpus = {"nova", "grande", "camada", "gatos", "turno"}
    caught = {m: {w for w in corpus if typo_hit(w, stems)} for m, stems in PATTERNS.items()}
    assert caught == {"school": {"camada"}, "ledger": {"gatos"}}
    assert typo_hit("auas", ["aula"]) and typo_hit("alua", ["aula"]) and typo_hit("aual", ["aula"])
    assert not typo_hit("aula", ["aula"])                     # an exact word is not a typo
    assert not typo_hit("aas", ["aula"])                      # three letters are too few
    assert not typo_hit("sol", ["sola"]) and not typo_hit("asno", ["ans"])
    assert not typo_hit("p1ova", ["p.ova"]) and not typo_hit("", ["aula"])


# ── a signal strong enough to put a name in front of the contact ─────────────────────────

@pytest.mark.parametrize("text, expected", [
    ("qual o saldo do mês?", True),
    ("a saída do prédio é pela direita", False),              # a weak word alone
    ("registra a saída de R$ 50", True),                      # …with the anchor
    ("uma entrada de cem reais", True),
    ("custa cem reais", False),                               # the anchor alone
    ("saldo e saída", True),                                  # a strong word beside the weak one
    ("", False),
])
def test_an_offer_needs_a_strong_word_or_an_anchored_weak_one(text, expected):
    assert LEXICON.offer_grade_match(text, ["ledger"]) is expected


def test_an_offer_has_no_tolerance_for_typos_and_no_module_of_its_own():
    assert LEXICON.skip_scope_for_domain("quais as auas", ["school"])
    assert not LEXICON.offer_grade_match("quais as auas", ["school"])
    assert LEXICON.offer_grade_match("quais as aulas", ["ledger", "school"])
    assert not LEXICON.offer_grade_match("quais as aulas", ["no_such_module"])


def test_without_an_anchor_a_weak_word_is_never_enough():
    lexicon = ScopeLexicon(fold=fold, patterns=PATTERNS, weak_terms={"ledger": ("saida",)})
    assert not lexicon.offer_grade_match("a saída de R$ 50", ["ledger"])
    assert lexicon.offer_grade_match("a entrada de R$ 50", ["ledger"])    # not declared weak here


# ── the vocabulary of a skill is its NAME ────────────────────────────────────────────────

def test_the_terms_are_the_stemmed_content_words_of_the_name():
    assert LEXICON.skill_name_terms("register_pet") == ("animal", "cadast")
    assert LEXICON.skill_name_terms("list_magazine") == ("listar", "revist")
    assert LEXICON.skill_name_terms("pets") == ()             # one word could only be a disjunction
    assert LEXICON.skill_name_terms("how_to") == ()           # …and so are fillers and one word
    assert LEXICON.skill_name_terms("no_such_skill") == ()
    assert NAME_STOPWORDS == set("de da do das dos e a o as os um uma para com em que meus minha".split())


def test_the_stopwords_are_the_callers():
    lexicon = ScopeLexicon(fold=fold, catalog=CATALOG, stopwords={"listar"})
    assert lexicon.skill_name_terms("list_magazine") == ()
    assert lexicon.skill_name_terms("how_to") == ("animal", "que")


def test_every_word_of_the_name_is_needed_to_skip_the_guard():
    skips = LEXICON.skip_scope_for_skill
    assert skips("Cadastra o ANIMAL Rex", ["list_magazine", "register_pet"]) is True
    assert skips("como conecto o telefone do meu animal?", ["register_pet"]) is False
    assert skips("Cadastra o animal Rex", ["pets"]) is False
    assert skips("Cadastra o animal Rex", []) is False
    assert skips(None, ["register_pet"]) is False             # type: ignore[arg-type]


def test_any_word_of_the_name_says_the_table_serves_it():
    serves = LEXICON.serves_from_the_table
    assert serves("que revista eu leio primeiro?", ["register_pet", "list_magazine"]) is True
    assert serves("que horas são?", ["register_pet", "list_magazine"]) is False
    assert serves("que revista eu leio primeiro?", []) is False
    assert serves("", ["list_magazine"]) is False


# ── nothing this turn can reach ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, reach, expected", [
    ("qual o saldo?", {"modules": ["ledger"]}, True),
    ("cadastra o animal Rex", {"surface_skills": ["register_pet"]}, True),
    ("um animal", {"surface_skills": ["register_pet"]}, False),
    ("um animal", {"offered_tools": ["register_pet"]}, True),
    ("como conecto o telefone?", {"platform_turn": True}, True),
    ("como conecto o telefone?", {"modules": ["ledger"], "surface_skills": ["register_pet"],
                                  "offered_tools": ["register_pet"]}, False),
    ("qual o saldo?", {}, False),
    ("", {"modules": ["ledger"]}, False),
])
def test_the_reach_of_a_turn_is_the_union_of_what_it_holds(text, reach, expected):
    args = {"modules": [], "surface_skills": [], **reach}
    assert LEXICON.in_reach_of_this_turn(text, **args) is expected
