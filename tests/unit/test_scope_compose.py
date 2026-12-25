"""The composition of a turn's scope: the rule, the bytes, the record and the tenant's facts.

The words are invented and arrive as parameters, which is the point: the tests pin what the module
does with them — where each one lands, byte for byte — and no sentence of anybody's prompt.
"""

from __future__ import annotations

import pytest

from cogno_persona import scope_compose
from cogno_persona.scope_compose import (
    MAX_SECTION_CHARS,
    MAX_SECTIONS_PER_DOCUMENT,
    MAX_SECTIONS_TOTAL_CHARS,
    MAX_TITLE_CHARS,
    MAX_TITLES,
    Contribution,
    FactsWording,
    ScopeTextDir,
    compose_definition,
    contribution_record,
    cut_text,
    digest_record,
    facts_section_count,
    flat_text,
    kept_contributions,
    kept_with_ids,
    render_tenant_facts,
    scope_with_the_facts,
    split_contributions,
    tenant_facts_rows,
)

WORDS = FactsWording(
    header="# FACTS", titles_lead="DOCS{corpus}, titles.", outline_lead="DOCS{corpus}, outline.",
    corpus=" of <{name}>", sections=" :: ", more_sections=" [{count} hidden]",
    more_documents="and {count} documents", catalog_lead="ITEMS {json}", more_items="and {count} items")


# ── the texts on disk ────────────────────────────────────────────────────────────────────

@pytest.fixture
def flat(tmp_path):
    root = tmp_path / "scopes"
    root.mkdir()
    (root / "alpha.txt").write_text("  Alpha covers ação.\n", encoding="utf-8")
    (root / "beta_two.txt").write_text("Beta.", encoding="utf-8")
    (root / "blank.txt").write_text(" \n", encoding="utf-8")
    (root / "notes.md").write_text("not a scope", encoding="utf-8")
    (root / "folder.txt").mkdir()
    (tmp_path / "secret.txt").write_text("outside", encoding="utf-8")
    (root / "linked.txt").symlink_to(tmp_path / "secret.txt")
    (root / "inside.txt").symlink_to(root / "beta_two.txt")
    (root / "no-id.txt").write_text("a name no id can have", encoding="utf-8")
    return root


def test_a_flat_directory_gives_one_text_per_id(flat):
    texts = ScopeTextDir(flat)
    assert texts.text("alpha") == texts.text(" alpha ") == "Alpha covers ação."
    assert texts.contribution(" beta_two ") == Contribution("beta_two", "Beta.")
    for absent in ("gamma", "blank", "folder", "notes", "", None):
        assert texts.text(absent) == "" and texts.contribution(absent) is None
    assert texts.text("inside") == "Beta."                     # a link that stays in the directory
    assert texts.ids() == {"alpha", "beta_two", "blank", "inside"}


@pytest.mark.parametrize("bad", ["../secret", "..", "/etc/hostname", "alpha.txt", "al*", "_", "linked", "no-id"])
def test_an_id_is_never_a_path(flat, bad):
    assert ScopeTextDir(flat).text(bad) == ""


def test_a_nested_layout_finds_the_text_inside_each_module(tmp_path):
    for module in ("one", "two"):
        (tmp_path / module / "prompts").mkdir(parents=True)
    (tmp_path / "one" / "prompts" / "scope.txt").write_text("One.", encoding="utf-8")
    texts = ScopeTextDir(str(tmp_path), "{id}/prompts/scope.txt")
    assert (texts.text("one"), texts.text("two")) == ("One.", "")
    assert texts.ids() == {"one"}


def test_a_layout_names_the_id_exactly_once(tmp_path):
    for bad in ("scope.txt", "{id}/{id}.txt"):
        with pytest.raises(ValueError, match="exactly one"):
            ScopeTextDir(tmp_path, bad)


def test_a_text_is_read_once(flat):
    texts = ScopeTextDir(flat)
    assert texts.text("alpha")
    (flat / "alpha.txt").write_text("Changed.", encoding="utf-8")
    assert texts.text("alpha") == "Alpha covers ação."
    assert ScopeTextDir(flat).text("alpha") == "Changed."


# ── the rule ─────────────────────────────────────────────────────────────────────────────

BASE = "Scheduling only.\n\nOther things are out."


def test_what_adds_nothing_is_dropped_and_both_halves_keep_their_order():
    given = [Contribution("a", "Alpha."), Contribution("own", "Scheduling   only."),
             Contribution("b", " Beta\ntwo. "), Contribution("again", "Beta two."),
             Contribution("void", " "), Contribution("none", None)]            # type: ignore[arg-type]
    kept, dropped = split_contributions(BASE, given)
    assert kept == (Contribution("a", "Alpha."), Contribution("b", "Beta\ntwo."))
    assert dropped == (Contribution("own", "Scheduling   only."), Contribution("again", "Beta two."),
                       Contribution("void", ""), Contribution("none", ""))
    assert kept_with_ids(BASE, given) == kept
    assert kept_contributions(BASE, [c.text for c in given]) == ("Alpha.", "Beta\ntwo.")
    assert split_contributions(BASE, None) == ((), ())
    assert kept_contributions(BASE, None) == ()


def test_a_contribution_with_no_id_still_has_one():
    assert split_contributions("", [(None, "x")])[0] == (Contribution("", "x"),)   # type: ignore[list-item]


def test_rendering_a_contribution_cannot_change_its_id():
    assert Contribution("a", "Hi {name}").rendered("Hi Customer A") == Contribution("a", "Hi Customer A")


# ── the composition, byte for byte ───────────────────────────────────────────────────────

def test_the_definitions_are_joined_after_the_base():
    out = compose_definition(BASE + "\n", ["Alpha.", "Beta."], union_rule="RULE", mark="--- MORE ---")
    assert out == (BASE + "\n\nRULE\n\n--- MORE ---\nAlpha.\n\n--- MORE ---\nBeta.")


@pytest.mark.parametrize("base, contributions", [
    (BASE + "\n", []), (BASE + "\n", None), (BASE + "\n", ["Scheduling only.", " "]),
    ("", ["Alpha."]),                                         # a guard already skipped stays skipped
])
def test_with_nothing_to_add_the_base_is_untouched(base, contributions):
    assert compose_definition(base, contributions, union_rule="RULE", mark="M") == base


# ── the record ───────────────────────────────────────────────────────────────────────────

def test_the_record_names_and_measures_and_never_quotes():
    rows = contribution_record([Contribution("a", "Alpha."), Contribution("b", "")], digest=str.upper)
    assert rows == [{"id": "a", "chars": 6, "sha": "ALPHA."}, {"id": "b", "chars": 0, "sha": ""}]
    assert digest_record("ação", digest=lambda t: f"<{len(t)}>") == {"sha": "<4>", "chars": 4}
    assert digest_record(None, digest=lambda t: "") == {"sha": "", "chars": 0}    # type: ignore[arg-type]


def test_the_keys_of_the_record_are_a_contract_with_whoever_reads_a_stored_trace():
    assert {k: v for k, v in vars(scope_compose).items()
            if k.startswith("SCOPE_") and k.endswith("_KEY")} == {
        "SCOPE_COMPOSED_KEY": "_scope_composed", "SCOPE_FACTS_KEY": "_scope_facts_titles",
        "SCOPE_SECTIONS_KEY": "_scope_facts_sections",
        "SCOPE_CONTRIBUTIONS_KEY": "_scope_contribution_ids",
        "SCOPE_DROPPED_KEY": "_scope_dropped_ids", "SCOPE_BASE_KEY": "_scope_base",
        "SCOPE_PROMPT_KEY": "_scope_prompt_final"}


def as_it_is(text: str) -> str:
    """The identity: what these tests pin is where each byte lands."""
    return text


def rows_of(titles):
    return tenant_facts_rows(titles, sanitize=as_it_is)


def count_of(titles) -> int:
    return facts_section_count(titles, sanitize=as_it_is)


# ── the facts: the ceilings ──────────────────────────────────────────────────────────────

def test_the_ceilings_are_these_because_moving_one_moves_a_prompt():
    assert (MAX_TITLES, MAX_TITLE_CHARS, MAX_SECTION_CHARS, MAX_SECTIONS_PER_DOCUMENT,
            MAX_SECTIONS_TOTAL_CHARS) == (20, 90, 60, 12, 1200)


def test_a_title_may_come_alone_or_with_its_sections():
    assert rows_of(["  Price \n list ", ("Syllabus", ["Week 1", " Week  1 ", "", None, "Week 2"]),
                              ("Bare", None), ["Listed", ["One"]], "Price list", "", None, 7]) == [
        ("Price list", (), 0), ("Syllabus", ("Week 1", "Week 2"), 0), ("Bare", (), 0),
        ("Listed", ("One",), 0), ("7", (), 0)]
    assert rows_of(None) == []


def test_long_titles_and_headings_are_cut():
    (title, sections, _), = rows_of([("t" * 200, ["s" * 200])])
    assert title == "t" * (MAX_TITLE_CHARS - 1) + "…"
    assert sections == ("s" * (MAX_SECTION_CHARS - 1) + "…",)
    assert cut_text("abc", 3) == "abc" and cut_text("ab cd", 4) == "ab…"
    assert flat_text(" a \n b ") == "a b" and flat_text(None) == ""


def test_what_does_not_fit_is_counted_per_document_and_over_the_block():
    many = rows_of([("One", [f"s{i}" for i in range(MAX_SECTIONS_PER_DOCUMENT + 3)])])
    assert len(many[0][1]) == MAX_SECTIONS_PER_DOCUMENT and many[0][2] == 3

    heading = "h" * (MAX_SECTION_CHARS - 2)
    docs = [(f"D{d}", [f"{heading}{i:02d}" for i in range(MAX_SECTIONS_PER_DOCUMENT)]) for d in range(3)]
    rows = rows_of(docs)
    assert sum(len(s) for _, shown, _ in rows for s in shown) == MAX_SECTIONS_TOTAL_CHARS
    assert [(len(shown), hidden) for _, shown, hidden in rows] == [(12, 0), (8, 4), (0, 12)]
    assert count_of(docs) == 20

    titles = [f"T{i}" for i in range(MAX_TITLES + 2)]
    rows = rows_of(titles)
    assert len(rows) == MAX_TITLES + 1 and rows[-1] == ("", (), 2)
    assert rows_of(titles[:MAX_TITLES])[-1] == (f"T{MAX_TITLES - 1}", (), 0)


# ── the facts: the rendered bytes ────────────────────────────────────────────────────────

def facts(*args) -> str:
    return render_tenant_facts(*args, wording=WORDS, sanitize=as_it_is)


def test_titles_alone():
    assert facts("Handbook", ["Price list", "Syllabus"]) == (
        "# FACTS\nDOCS of <Handbook>, titles.\n- Price list\n- Syllabus")
    assert facts("", ["Price list"]) == "# FACTS\nDOCS, titles.\n- Price list"


def test_one_document_with_sections_changes_the_lead_of_the_whole_block():
    out = facts("  ", [("Syllabus", ['Week "1"', "Ação"]), "Price list"])
    assert out == '# FACTS\nDOCS, outline.\n- Syllabus :: "Week \\"1\\""; "Ação"\n- Price list'


def test_the_hidden_ones_are_counted_in_place():
    many = [f"s{i}" for i in range(MAX_SECTIONS_PER_DOCUMENT + 1)]
    out = facts("", [("One", many)] + [f"T{i}" for i in range(MAX_TITLES + 4)]).split("\n")
    assert out[2].endswith('"s11" [1 hidden]')
    assert out[-1] == "- and 5 documents" and len(out) == 2 + MAX_TITLES + 1


def test_the_catalogue_is_the_second_half_of_the_same_block():
    assert facts("", ["Price list"], ["Shampoo", " Hair  cut ", "Shampoo"]) == (
        "# FACTS\nDOCS, titles.\n- Price list\nITEMS {json}\n- Shampoo\n- Hair cut")
    assert facts("ignored", None, ["Shampoo"]) == "# FACTS\nITEMS {json}\n- Shampoo"
    assert facts("", [], [f"I{i}" for i in range(MAX_TITLES + 1)]).endswith("\n- I19\n- and 1 items")


def test_the_tenants_text_is_never_read_as_a_template():
    out = facts("{name} {corpus} \\1", ["{count}", ("{corpus}", ["{count}"])], ["{count}"])
    assert out == ("# FACTS\nDOCS of <{name} {corpus} \\1>, outline.\n- {count}\n"
                   '- {corpus} :: "{count}"\nITEMS {json}\n- {count}')


MARK = "[[CALL"


def guard(text: str) -> str:
    """A host's guard, in small: the marker its prompts use never survives it."""
    return text.replace(MARK, "[call")


def test_no_string_of_the_tenant_reaches_the_block_without_the_guard():
    """Every slot, each with the marker whole, split over two lines and twice; and the pair: without the
    guard the marker is in the block as many times as it was given."""
    def said(n: int) -> str:
        return f"T{n} {MARK} x]] and [[CALL\ny]] {MARK}z"
    given = (said(0), [said(1), (said(2), [said(3), said(4)]), said(5) + "t" * 200], [said(6), said(7)])
    bare = render_tenant_facts(*given, wording=WORDS, sanitize=as_it_is)
    assert bare.count(MARK) == 3 * 8
    out = render_tenant_facts(*given, wording=WORDS, sanitize=guard)
    assert MARK not in out and out.count("[call") == 3 * 8
    assert all(f"T{n} " in out for n in range(8)) and out.count("\n") == bare.count("\n")


def test_a_marker_split_over_lines_is_put_together_before_the_guard_looks_and_never_after():
    seen: "list[str]" = []

    def looking(text: str) -> str:
        seen.append(text)
        return text.replace("[[ CALL", "\n\n")
    out = render_tenant_facts("a  [[\n CALL", ["b [[\tCALL c"], [7, None, " "], wording=WORDS,
                              sanitize=looking)
    assert set(seen) == {"a [[ CALL", "b [[ CALL c", "7"}, "flat, and never asked about nothing"
    assert out == "# FACTS\nDOCS of <a>, titles.\n- b c\nITEMS {json}\n- 7"


def test_the_ceilings_and_the_counts_are_over_what_the_guard_answers():
    def longer(text: str) -> str:
        return "" if text == "gone" else text * 40 if text == "long" else "same"
    docs = [("gone", ["One"]), ("long", ["long", "Two", "Three", "gone"])]
    (row,) = tenant_facts_rows(docs, sanitize=longer)
    assert len(row[0]) == MAX_TITLE_CHARS and [len(s) for s in row[1]] == [MAX_SECTION_CHARS, 4]
    assert row[2] == 0 and facts_section_count(docs, sanitize=longer) == 2
    assert facts_section_count(docs, sanitize=as_it_is) == 5


def test_there_is_no_way_to_render_the_facts_without_saying_what_guards_them():
    for call in (lambda: render_tenant_facts("", ["x"], wording=WORDS),       # type: ignore[call-arg]
                 lambda: tenant_facts_rows(["x"]),                            # type: ignore[call-arg]
                 lambda: facts_section_count(["x"])):                         # type: ignore[call-arg]
        with pytest.raises(TypeError, match="sanitize"):
            call()


@pytest.mark.parametrize("titles, items", [(None, None), ([], []), (["", None], [" "])])
def test_nothing_published_is_no_block_at_all(titles, items):
    assert facts("Handbook", titles, items) == ""


def test_the_facts_go_after_the_slot_and_never_into_an_empty_one():
    assert scope_with_the_facts("SCOPE", "# FACTS") == "SCOPE\n\n# FACTS"
    assert scope_with_the_facts("", "# FACTS") == ""
    assert scope_with_the_facts("SCOPE", "") == "SCOPE"
