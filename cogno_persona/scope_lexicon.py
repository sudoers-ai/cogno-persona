r"""
cogno_persona.scope_lexicon — does the message speak a vocabulary this persona owns?

A relevance guard that reads one message with no context refuses sentences whose subject is
somewhere else: a professional acting on their own agenda («esse pedido pode recusar»), an
entry named after something («apaga o lançamento da padaria» reads, without the ledger, as a
sentence about a bakery). A false BLOCK refuses a legitimate customer and no later stage can
take it back. This module is the deterministic answer that comes before the guard: when the text
carries the vocabulary of a module or of a tool the persona holds, the turn is in scope and the
model is not asked.

**The matching is here; the VOCABULARY is yours.** Which stems belong to which module, which of
them are ambiguous and what the skills are called is a deployment's own table, in the language its
contacts write. :class:`ScopeLexicon` takes them once and answers.

**The trade, stated.** The guard is a COST gate and fails OPEN. A false hit here costs one pipeline
run, in which the persona answers in character or declines and every later check still holds; a miss
costs a refused customer. So the matching leans to the hit — stems and not words, a tolerant pass
for typos. That holds only for a decision that SKIPS the guard. A decision that puts something in
front of the contact needs a stronger signal, and has its own method
(:meth:`ScopeLexicon.offer_grade_match`).

Pure: no I/O, no model, nothing logged — the text is the contact's.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Collection, Iterable, Mapping, Optional, Sequence

from cogno_persona.skills import SkillInfo

#: Portuguese function words, which carry no vocabulary in a skill's NAME. Short and closed on
#: purpose: matching a whole name is already a conjunction, so dropping one filler word only makes
#: it easier to satisfy by one term. A catalogue in another language hands in its own.
NAME_STOPWORDS: "frozenset[str]" = frozenset({
    "de", "da", "do", "das", "dos", "e", "a", "o", "as", "os",
    "um", "uma", "para", "com", "em", "que", "meus", "minha"})

# Prefix length for a word of a skill's name, so «Cadastro» also answers to «cadastra».
_NAME_STEM = 6
# A name has to carry at least this many content words to be usable. A ONE-word name would make the
# conjunction a disjunction by arithmetic — it would hit every sentence containing that word.
_MIN_NAME_TOKENS = 2
# The shortest word, and the shortest stem, the tolerant pass looks at.
_MIN_TYPO_CHARS = 4


# ── the TOLERANT pass: the two typos a human makes ───────────────────────────────────────
#
# A word of the text matches a PLAIN-LETTER stem (one with a space or a regex in it is excluded)
# only when it shares the FIRST letter and exactly one of two things holds:
#
#   (a) one INTERNAL letter is missing: «auas»~«aula», «trma»~«turma», «grde»~«grade»; or
#   (b) two ADJACENT letters are swapped: «tumra»~«turma».
#
# Deliberately NOT "one edit of any kind". A substitution makes real words collide (nova/nota,
# gosto/gasto, salto/saldo), an extra letter does the same (grande/grade, perdido/pedido), and
# dropping the LAST letter matches every word that starts with the stem minus its end. Narrowing to
# (a)+(b) closes those by construction, so there is no deny list to maintain. A few real words
# still collide («horrível» is «horari» without its internal «a»); a deployment that adds a stem
# should sweep its own corpus for new ones.

def _drop_or_swap(prefix: str, root: str) -> bool:
    """Is ``prefix`` exactly ``root`` with one INTERNAL letter dropped, or with two ADJACENT letters
    swapped? The caller passes the right-length prefix: ``len(root) - 1`` for the drop,
    ``len(root)`` for the swap."""
    n = len(root)
    if len(prefix) == n - 1:                       # (a) one internal letter removed
        return any(prefix == root[:i] + root[i + 1:] for i in range(1, n - 1))
    if len(prefix) == n:                           # (b) two adjacent letters swapped
        return any(prefix == root[:i] + root[i + 1] + root[i] + root[i + 2:]
                   for i in range(n - 1))
    return False


def typo_hit(folded: str, patterns: Iterable[str]) -> bool:
    """Does any word of ``folded`` misspell a stem of ``patterns`` in one of the two ways above?

    For a caller that has already failed to match exactly. Public so a deployment can sweep its own
    corpus for the real words a new stem would catch."""
    words = [w for w in re.findall(r"[a-z]+", folded) if len(w) >= _MIN_TYPO_CHARS]
    if not words:
        return False
    for root in patterns:
        if len(root) < _MIN_TYPO_CHARS or not root.isalpha():
            continue
        for w in words:
            if w[0] != root[0]:
                continue
            if (_drop_or_swap(w[:len(root) - 1], root)
                    or _drop_or_swap(w[:len(root)], root)):
                return True
    return False


@dataclass(frozen=True, eq=False)
class ScopeLexicon:
    """One deployment's vocabulary, and the questions asked of it.

    ``fold``
        lower-cases and strips accents; the stems are written the way it leaves the text.
    ``patterns``
        ``{module: stems}`` — regex fragments, usually bare stems («agend» hits agenda, agendar).
        A module with no entry never matches.
    ``weak_terms``
        ``{module: stems}``, a subset of ``patterns``: the words of a module that are also ordinary
        words of the language. Read only by :meth:`offer_grade_match`.
    ``anchor``
        a regex over folded text that turns a weak hit into a real one (money in the sentence, for
        a ledger). Left out, a weak term alone is never enough.
    ``catalog``
        the deployment's skills. Their NAMES are the vocabulary of the tools, because a name is
        written for the people who use it and in their language.
    ``stopwords``
        the words of a name that carry no vocabulary.

    The tables are read at each call and never copied, so a mapping a host changes is seen.
    """

    fold: Callable[[str], str]
    patterns: "Mapping[str, Sequence[str]]" = field(default_factory=dict)
    weak_terms: "Mapping[str, Sequence[str]]" = field(default_factory=dict)
    anchor: "Optional[str | re.Pattern[str]]" = None
    catalog: "Iterable[SkillInfo]" = ()
    stopwords: "Collection[str]" = NAME_STOPWORDS

    # ── the vocabulary of a MODULE ───────────────────────────────────────────────────────

    def skip_scope_for_domain(self, text: str, modules: Iterable[str]) -> bool:
        """True when ``text`` carries the vocabulary of one of ``modules`` — the turn is in scope
        and the guard is not asked.

        No modules, or none with an entry, never skips: this only ever REDUCES how often the guard
        is asked. After the exact search comes the tolerant one (:func:`typo_hit`), because a guard
        reading a misspelt word of the persona's own craft would block it."""
        patterns: "list[str]" = []
        for module in modules:
            patterns.extend(self.patterns.get(module, ()))
        if not patterns:
            return False
        folded = self.fold(text or "")
        if re.search("|".join(patterns), folded):
            return True
        return typo_hit(folded, patterns)

    def offer_grade_match(self, text: str, modules: Iterable[str]) -> bool:
        """The vocabulary of ``modules`` carries ``text`` STRONGLY enough to put a persona's name in
        front of the contact ("that is Gama's — shall I hand you over?").

        The same patterns as :meth:`skip_scope_for_domain`, with two differences: a hit made ONLY
        by the module's weak terms does not count unless the text carries the ``anchor``, and there
        is no tolerance for typos."""
        folded = self.fold(text or "")
        if not folded:
            return False
        for module in modules:
            weak = set(self.weak_terms.get(module, ()))
            strong = [p for p in self.patterns.get(module, ()) if p not in weak]
            if strong and re.search("|".join(strong), folded):
                return True
            if (weak and re.search("|".join(sorted(weak)), folded)
                    and self.anchor is not None and re.search(self.anchor, folded)):
                return True
        return False

    # ── the vocabulary of a SKILL ────────────────────────────────────────────────────────

    def skill_name_terms(self, skill_id: str) -> "tuple[str, ...]":
        """The stemmed content words of ``skill_id``'s NAME in the catalogue — its vocabulary.

        ``()`` for an id the catalogue does not carry, and for a name with fewer than two content
        words, which could not be matched as a conjunction."""
        for info in self.catalog:
            if info.id == skill_id:
                tokens = tuple(sorted({
                    tok[:_NAME_STEM]
                    for tok in re.split(r"[^a-z0-9]+", self.fold(info.name).lower())
                    if len(tok) >= 3 and tok not in self.stopwords}))
                return tokens if len(tokens) >= _MIN_NAME_TOKENS else ()
        return ()

    def skip_scope_for_skill(self, text: str, skill_ids: Iterable[str]) -> bool:
        """True when ``text`` speaks the FULL name of a skill this turn offers: a persona holding
        the tool may not be blocked for talking about it.

        EVERY content word of the name must be there. One of them is not enough, because a hit here
        switches a guard off and one word of a name is usually an ordinary word."""
        folded = self.fold(text or "").lower()
        for skill_id in skill_ids:
            terms = self.skill_name_terms(skill_id)
            if terms and all(term in folded for term in terms):
                return True
        return False

    def serves_from_the_table(self, text: str, tool_names: Iterable[str]) -> bool:
        """Does the request name the SUBJECT of some tool this turn actually holds?

        ``tool_names`` is the turn's real tool surface, after every gate: the question is what is
        EXECUTABLE. ANY content word is enough here, unlike in :meth:`skip_scope_for_skill`: this
        does not switch a guard off, it answers whether there was a way to serve the request, and
        a contact names the object they want far more often than the action the skill is named by."""
        folded = self.fold(text or "").lower()
        if not folded:
            return False
        for name in tool_names:
            if any(term in folded for term in self.skill_name_terms(name)):
                return True
        return False

    # ── the NEGATIVE ─────────────────────────────────────────────────────────────────────

    def in_reach_of_this_turn(self, text: str, *, modules: Iterable[str],
                              surface_skills: Iterable[str], platform_turn: bool = False,
                              offered_tools: "Optional[Iterable[str]]" = None) -> bool:
        """Does ANYTHING this turn can reach speak the vocabulary of what was asked?

        Its ``False`` is the useful half. What a persona HAS says nothing about what it lacks; this
        does, and a judge that is told "nothing on this turn serves the request" can tell a reply
        that honestly declines from one that ignored a tool it had.

        The reach arrives as DATA — ``modules``, ``surface_skills``, ``offered_tools`` — and not as
        a persona, because a turn's reach may be the union of several: a host that lets one persona
        consult another adds a term to each argument and nothing here changes. ``platform_turn`` is
        the host's own answer for a question about the platform itself, which is always in reach.
        An empty reach answers ``False``."""
        if platform_turn:
            return True
        if not text:
            return False
        return (self.skip_scope_for_domain(text, modules)
                or self.skip_scope_for_skill(text, surface_skills)
                or self.serves_from_the_table(text, offered_tools or ()))


__all__ = ["NAME_STOPWORDS", "ScopeLexicon", "typo_hit"]
