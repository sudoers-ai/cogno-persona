r"""
cogno_persona.routing — which persona answers this turn, and who asked for it by name.

Two readings of the same question, and they are independent of each other:

* :class:`PersonaRequests` — *did the contact ask for one of OUR personas, by a name we know?*
  Deterministic, no model and no embedding: a closed set of request frames («me transfira para a
  X», "talk to the X", «hablar con X») over the host's own name map. It also answers the three
  questions that follow a request: was it the WHOLE message, what is left once it is taken out,
  and was it for the persona already answering.
* :class:`PersonaRouter` — *which persona is this text ABOUT?* The thin orchestration around
  :class:`~cogno_persona.selector.PersonaSelector` for a host that routes by similarity: it holds
  the candidates and the base, and threads the active persona for inertia.

**What is data here, and what is yours.** The frames and the tables they are built from are
LANGUAGE data — the grammar of asking to be handed over, in Portuguese, English and Spanish — and
they hold no name, no persona and no text a product says. Everything that belongs to a deployment
arrives as a parameter:

* the NAME MAP (``{folded name: persona_id}``): display names, ids, role words, the words a
  contact uses for the front desk. This module never invents a name;
* ``fold`` and ``search``: how the host lower-cases and strips accents, and how it looks for a
  pattern while skipping a negated one («não quero falar com a X» asks for nobody). A host has
  other matchers that fold and that negate; two of them must not disagree about what a negation
  is, so the function is handed in and never copied here;
* what to SAY to a contact who asked for whoever is already answering. This module reports the
  fact (:class:`ActiveAsk`); the sentence is the product's.

Pure: no I/O, no clock, nothing logged — a request is the contact's own text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Collection, Iterable, Mapping, Optional, Sequence

from cogno_persona.selector import PersonaSelector, Reranker
from cogno_persona.types import Persona

#: Lower-cases and strips accents: ``fold("Não") == "nao"``. It is also called one character at a
#: time (:meth:`PersonaRequests.persona_request_removed`), so it must be a per-character rewrite
#: — a character may become none or several — and must not trim or collapse blanks.
Fold = Callable[[str], str]
#: ``search(patterns, folded_text)``: does any regex of ``patterns`` match, outside a negation?
Search = Callable[["tuple[str, ...]", str], bool]


# ── The closed TABLES the Portuguese frames are DERIVED from ─────────────────────────────
#
# Each table is the WHOLE vocabulary of its slot, and every frame that needs the slot is
# generated from it — so the frame with the clitic («me transfira») and the bare one
# («transfira») can never list different verbs, and whoever adds a verb sees the list it joins.
# A hand-enumerated list beside a rule drifts from it; a table the regex is built from cannot.
#
# The imperative of each transfer verb, in both registers a contact writes: the formal
# (subjunctive-based: «transfira», «passe», «encaminhe») and the informal (indicative-based:
# «transfere», «passa», «encaminha»). ``transferir`` is irregular (e→i in the subjunctive), which
# is why this is a table of FORMS and not a suffix rule over infinitives.
#
# **The informal column is AMBIGUOUS, and that is a property of the grammar, not of a word
# list:** the tu-imperative of a regular verb IS its 3rd-person present indicative. «Passa pra
# X» is a request; «a ligação passa para a X», «ele transfere para a X toda sexta» are
# DESCRIPTIONS — and a description that switches persona is worse than a request left
# unrecognised. So the informal column only counts where a SUBJECT cannot stand: at the START of
# a clause (see ``CLAUSE_START``) or after the clitic «me». The formal column has no
# 3rd-person-indicative reading and counts anywhere.
#
# ``devolver`` is here and not with ``voltar`` below because it is transitive like the other
# three (its object is «me» or the conversation), so it takes the same slots and the same two
# grammars: «me devolve pra X» is a contact asking to be handed BACK.
TRANSFER_IMPERATIVES: "tuple[tuple[str, str, str], ...]" = (
    # (infinitive,  formal,       informal)
    ("transferir", "transfira", "transfere"),
    ("passar", "passe", "passa"),
    ("encaminhar", "encaminhe", "encaminha"),
    ("devolver", "devolva", "devolve"),
)
#: The possessive determiners, each with the article it may carry: «com seu X», «com o seu X».
POSSESSIVES: "tuple[tuple[str, str], ...]" = (("o", "seu"), ("a", "sua"))


def alternation(words: "Iterable[str]") -> str:
    """A regex alternation over closed ``words``, LONGEST first (so a prefix never shadows)."""
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


_TRANSFER_VERBS = alternation([f for _, formal, informal in TRANSFER_IMPERATIVES
                               for f in (formal, informal)])
_TRANSFER_VERBS_FORMAL = alternation([formal for _, formal, _ in TRANSFER_IMPERATIVES])
_TRANSFER_VERBS_INFORMAL = alternation([informal for _, _, informal in TRANSFER_IMPERATIVES])
#: What may OPEN a clause before an informal imperative without being its subject: a greeting, or
#: one of the discourse adverbs a contact puts in front of a request. A chain of them is allowed
#: («oi, agora passa pra X»), but the chain itself must start the clause — «o professor AGORA
#: passa para a X» still has a subject in front. A VOCATIVE («Delta, passa pra Gama») needs no
#: entry: the comma already ends the clause. Without a comma a name in front IS a subject («Delta
#: passa pra Gama» is a description), so there is deliberately no vocative-without-comma.
CLAUSE_OPENERS: "tuple[str, ...]" = (
    "oi", "ola", "bom dia", "boa tarde", "boa noite",          # greetings
    "ja", "agora", "por favor", "entao", "pode",               # discourse adverbs / «pode …»
)
#: The start of a clause: the text's own start or the punctuation that ends the previous clause,
#: then any chain of :data:`CLAUSE_OPENERS`. A regex fragment, for a host that builds a frame of
#: its own on the same grammar.
CLAUSE_START = (r"(?:^|[.!?,;:]\s*)(?:(?:" + alternation(CLAUSE_OPENERS) + r")[,!.]?\s+)*")
# The words that may sit AROUND a request by name without being a subject of their own — what is
# left of «Oi, agora me transfira para a Delta, por favor. Obrigado!» once the request itself is
# taken out. ONE table, built from ``CLAUSE_OPENERS`` (a greeting in front of a request is framing
# here for the same reason it is there) plus the courtesies and pronouns a request is wrapped in.
# It is the whole vocabulary of its slot: a word that is not here makes the message NOT bare,
# which is the conservative side.
_REQUEST_COURTESIES: "tuple[str, ...]" = ("obrigado", "obrigada", "me", "eu", "voce", "vc")
BARE_REQUEST_FRAMING: "frozenset[str]" = frozenset(
    word for phrase in (*CLAUSE_OPENERS, *_REQUEST_COURTESIES) for word in phrase.split())
#: The CLOSED list of objects that may stand between the verb and «para» — each one names the
#: CONVERSATION being handed over, never a thing being forwarded: «transfere a conversa para o
#: X», «passa a gente pra X». NOT an open slot: an open one swallows «o e-mail» (see the adverbs
#: in the frames). «nos» is «nós» folded.
CONVERSATION_OBJECTS: "tuple[str, ...]" = (
    "a conversa", "o atendimento", "o chat", "a gente", "nos")
_CONVERSATION_OBJECT = r"(?: (?:" + alternation(CONVERSATION_OBJECTS) + r"))?"
# The preposition, with its contracted forms: «para», «pra», and «pro» (= «para o»).
_TO = r" (p(a)?ra|para|pro) (a |o )?"
_POSSESSIVE_DETERMINERS = "|".join(f"{art} {poss} |{poss} " for art, poss in POSSESSIVES)
# The CLOSED adverb list between the verb and «para» (see the clitic frame below for why it is a
# list and not a count). Shared by both transfer frames and by the way-back frames.
_TRANSFER_ADVERBS = (r"(?: (?:de volta|agora|ja|logo|entao|rapido|por favor|novamente"
                     r"|outra vez))?")
# What may NOT follow the name on the BARE frame: a determiner opening a noun phrase. «Encaminha
# pra X esse documento» / «passa pra X o recado» is forwarding an OBJECT to X — the same
# direct-object trap the adverb list closes BEFORE «para», here AFTER the name. A closed list of
# determiners, not "any word".
_OBJECT_AFTER_NAME = (r"(?! (?:o|a|os|as|um|uma|esse|essa|esses|essas|este|esta|estes|estas"
                      r"|isso|isto|aquele|aquela|meu|minha|meus|minhas|seu|sua|seus|suas)\b)")
# The name ENDS the clause: end of text, punctuation, or «por favor»/«agora». A persona's ROLE is
# also a common noun («preciso do financeiro de outubro», «volta pro financeiro do mês passado»),
# and only a name that closes the clause is the persona rather than the thing.
_NAME_ENDS_CLAUSE = r"(?=\s*(?:$|[.!?,;:]|por favor\b|agora\b))"
#: The verbs a contact puts in front of an infinitive to ASK for something: «quero falar com a
#: X», «quero voltar para a X». One table for every frame that needs the slot.
WANT_VERBS: "tuple[str, ...]" = ("quero", "queria", "gostaria de", "posso", "pode", "preciso")

# ── THE WAY BACK ─────────────────────────────────────────────────────────────────────────
#
# Going back to whoever was answering before is a request BY NAME like every other; it has its own
# table because of its grammar. ``voltar`` is INTRANSITIVE: its subject is whoever goes back, so
# ANY subject in front makes it a description («ela volta pra X», «espero que ela volte para a
# X»), in the formal column as much as in the informal one. Both of its imperatives therefore
# count only at the START of a clause, and its infinitive only after one of ``WANT_VERBS``. «De
# volta pra X» counts at the start of a clause too. And all three demand that the name END the
# clause (``_NAME_ENDS_CLAUSE``).
#
# The words a contact uses for the front desk («recepção») are NAMES, not frames: put them in the
# name map, and every frame reads them.
RETURN_IMPERATIVES: "tuple[tuple[str, str, str], ...]" = (
    # (infinitive, formal,  informal)
    ("voltar", "volte", "volta"),
)
_RETURN_VERBS = alternation([f for _, formal, informal in RETURN_IMPERATIVES
                             for f in (formal, informal)])
_RETURN_INFINITIVES = alternation([inf for inf, _, _ in RETURN_IMPERATIVES])

#: The request frames, over FOLDED text. ``{name}`` is the escaped key of the name map.
REQUEST_FRAMES: "tuple[str, ...]" = (
    r"\b(falar|conversar|papo|contato|contacto|atendimento) com (a |o |a sra\.? |o sr\.? |a dona |"
    + _POSSESSIVE_DETERMINERS + r")?({name})\b",
    r"\b(" + alternation(WANT_VERBS) + r") (falar|conversar) com (a |o )?({name})\b",
    # A CLOSED list of adverbs between the verb and "para": «me transfira DE VOLTA para a X» is a
    # request, «me encaminha O E-MAIL para a X» is forwarding a document, and the two have the
    # same shape. A count of free words cannot tell them apart — what separates an adverb from an
    # object is not its size — so the list says what the phrase IS, and whoever needs one more
    # adverb adds an item and sees the whole list. No accents: the text arrives folded.
    r"\bme (" + _TRANSFER_VERBS + r")" + _CONVERSATION_OBJECT + _TRANSFER_ADVERBS
    + _TO + r"({name})\b",
    # The BARE imperative: «Transfira para o X», «transfere pra X». The same verbs, the same
    # adverbs, the same «para» — without the clitic, and with the object-after guard above.
    #
    # Two frames and not one, because the two columns of the table are two grammars: the FORMAL
    # imperative anywhere, the INFORMAL one only at the start of a clause (the table's note says
    # why).
    r"\b(" + _TRANSFER_VERBS_FORMAL + r")" + _CONVERSATION_OBJECT + _TRANSFER_ADVERBS
    + _TO + r"({name})\b" + _OBJECT_AFTER_NAME,
    CLAUSE_START + r"(" + _TRANSFER_VERBS_INFORMAL + r")" + _CONVERSATION_OBJECT
    + _TRANSFER_ADVERBS + _TO + r"({name})\b" + _OBJECT_AFTER_NAME,
    # «preciso do X», «quero a X» — a need stated about a persona. Only when the name ENDS the
    # clause: «preciso do financeiro de outubro» is a report, and «preciso do X pra assinar» is a
    # task for X. An unrecognised need is the conservative side.
    r"\b(preciso|quero|queria) (do |da |o |a )({name})" + _NAME_ENDS_CLAUSE,
    # The way back (see the block above ``RETURN_IMPERATIVES``).
    CLAUSE_START + r"(" + _RETURN_VERBS + r")" + _TRANSFER_ADVERBS + _TO + r"({name})"
    + _NAME_ENDS_CLAUSE,
    CLAUSE_START + r"de volta" + _TO + r"({name})" + _NAME_ENDS_CLAUSE,
    r"\b(" + alternation(WANT_VERBS) + r") (" + _RETURN_INFINITIVES + r")" + _TRANSFER_ADVERBS + _TO
    + r"({name})" + _NAME_ENDS_CLAUSE,
    # English. The determiner slot takes the article and the possessive, as the Portuguese one
    # does. The INDEFINITE ("talk to A coordinator") is left out on purpose: it asks for any
    # holder of a role, which is a question about the staff and not a request for this persona.
    # No `(want|would like) to` alternation is needed — this is a search, so "i want to speak with
    # the X" matches on its tail.
    r"\b(talk|speak|chat) (to|with) (the |our |your )?({name})\b",
    r"\b(transfer|switch|pass|hand) me (over )?to (the |our |your )?({name})\b",
    # Spanish.
    r"\bhablar con (la |el )?({name})\b",
)

# ── what OPENS the rest of a message once a request is taken out of it ───────────────────
#
# A connector («e», «e depois», «então»), and the request ADDRESSED to the very persona that will
# answer («peça a ela para …», «diga a ele que …» — she IS «ela»). A CLOSED table, read only at
# the START of the rest; anything else stays as the contact wrote it. The rest is the contact's
# ORIGINAL text, so both spellings of «então» are listed. The connectors are read twice: here, and
# as framing BEFORE a request, so «e então, transfira para a X» opens with the request as much as
# «transfira para a X …» does.
_CONNECTORS: "tuple[str, ...]" = ("e", "e depois", "e entao", "e então", "entao", "então",
                                  "depois")
#: Their words as FOLDED text spells them (the accented spelling folds to the plain one beside it).
CONNECTOR_WORDS: "frozenset[str]" = frozenset(
    w for c in _CONNECTORS for w in c.split() if w.isascii())
_LEAD_INS = re.compile(
    r"^(?:(?:" + "|".join(re.escape(c).replace(r"\ ", r"\s+") for c in _CONNECTORS)
    + r")\s*,?\s+)?"
    r"(?:(?:pe[cç]a|pede|diga|diz|pergunte|pergunta|avise|avisa)\s+"
    r"(?:a\s+ela|a\s+ele|pra\s+ela|pra\s+ele|para\s+ela|para\s+ele|lhe)\s+"
    r"(?:para|pra|que|se)\s+)?",
    re.IGNORECASE)
# The blanks and punctuation a cut leaves on the edges of what is left.
_EDGES = " \t,;:.-—–"
_WORDS = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ActiveAsk:
    """The contact asked for the persona ALREADY answering. ``rest``: what else the message
    asked, in the contact's own words; ``""`` when the request was the whole message."""

    persona_id: str
    rest: str = ""


@dataclass(frozen=True)
class PersonaRequests:
    """Reads requests for a persona by name, with the host's own ``fold`` and ``search``.

    Built once per process and shared: it holds no state. ``names`` — the first argument every
    method shares after the text — maps a FOLDED name to a persona id; which names are in it is
    the host's decision, and a name that is not there is never a request.
    """

    fold: Fold
    search: Search

    def _whole(self, text: str) -> str:
        """The reading of a whole message: folded, with no blank at either end — a leading one is
        invisible to its author and fatal to a pattern anchored at the start."""
        return self.fold(text).strip()

    def explicit_persona_request(self, text: str, names: Mapping[str, str]) -> Optional[str]:
        """The ``persona_id`` the contact asked for by name, or ``None``.

        Longest names are tried first, so a two-word name is not shadowed by a shorter key, and
        a negated request («não quero falar com a X») is not a request."""
        said = self.explicit_persona_request_name(text, names)
        return names[said] if said is not None else None

    def explicit_persona_request_name(self, text: str, names: Mapping[str, str]) -> Optional[str]:
        """The KEY of ``names`` the contact asked by — the folded name that matched — or ``None``.

        The same search as :meth:`explicit_persona_request`, which is this with the id looked up,
        so the two can never disagree about WHETHER there was a request. It is for a reader that
        has to say the name back: a person's name and her role resolve to the same persona and are
        two different things to repeat to the contact."""
        if not text or not names:
            return None
        folded = self._whole(text)
        for name in sorted(names, key=len, reverse=True):
            key = re.escape(name.strip().lower())
            if not key:
                continue
            if self.search(tuple(f.format(name=key) for f in REQUEST_FRAMES), folded):
                return name
        return None

    def display_names_said(self, text: str, names: Mapping[str, str],
                           rows: "Iterable[Sequence[str]]", *,
                           roles: "Iterable[str]" = ()) -> "tuple[str, ...]":
        """The persona ids whose DISPLAY NAME ``text`` carries — whole folded words, in row order.

        No request frame is asked for: «Gama, me manda a lista» carries a name and asks for no
        hand-over. That is why the key must already be in ``names``: the full display name, or one
        of its words that the host's map gave to EXACTLY that persona. Never her ROLE nor her id:
        ``roles`` are the catalogue's role words, and a key that is one of them, or the id itself,
        does not count — it names a position, not a person.

        ``rows`` are the roster, ``(persona_id, display_name, …)``."""
        if not text or not names:
            return ()
        folded = self._whole(text)
        role_words = {self._whole(str(r or "")) for r in roles or ()} - {""}
        out: "list[str]" = []
        for row in rows or ():
            pid = str(row[0] or "").strip().upper() if row else ""
            shown = self._whole(str(row[1] or "")) if len(row) > 1 else ""
            if not pid or not shown or pid in out:
                continue
            for key in dict.fromkeys([shown, *shown.split()]):
                if (str(names.get(key) or "").strip().upper() != pid or key in role_words
                        or key == self._whole(pid)):
                    continue
                if re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", folded):
                    out.append(pid)
                    break
        return tuple(out)

    def bare_persona_request(self, text: str, names: Mapping[str, str]) -> bool:
        """Was a request by name the WHOLE message — «me transfira para a Delta.» and nothing else?

        ``True`` only when there is a request and, once every stretch the SAME frames match for
        that name is taken out of the SAME folded text, what is left is punctuation and
        :data:`BARE_REQUEST_FRAMING` — a greeting, «agora», «por favor», «obrigado». One word
        outside that table («…, boleto») and the message carries a subject of its own.

        Leans to ``False``: a bare request read as carrying a subject costs a superfluous "what
        else did they want?", and the opposite error drops the subject the contact did bring."""
        said = self.explicit_persona_request_name(text, names)
        if said is None:
            return False
        rest = _frames_for(said).sub(" ", self._whole(text))
        return all(word in BARE_REQUEST_FRAMING for word in _WORDS.findall(rest))

    def persona_request_removed(self, text: str, names: Mapping[str, str], *,
                                framing: "Collection[str]" = ()) -> Optional[str]:
        """``text`` with the request by name that OPENS it taken out — the contact's own characters
        for the rest — or ``None`` when there is no request or it does not open the message.

        ONLY the first match is cut, and only when what stands before it is framing
        (:data:`BARE_REQUEST_FRAMING`, the caller's ``framing`` words, punctuation and blanks): a
        later match is the contact's own words about a NAMESAKE («…diga que a vizinha quer falar
        com a Gama do terceiro andar»), and cutting it changes what was asked. The frames match the
        FOLDED text, so each original character is folded alone and the match removes the
        characters it came from; accents, case and spelling of the rest are the contact's. Blanks
        are collapsed and the edges trimmed of what a cut leaves behind."""
        said = self.explicit_persona_request_name(text, names)
        if said is None:
            return None
        src = (text or "").strip()
        owner: "list[int]" = []
        parts: "list[str]" = []
        for i, ch in enumerate(src):
            f = self.fold(ch)
            parts.append(f)
            owner.extend([i] * len(f))
        folded = "".join(parts)
        m = _frames_for(said).search(folded)
        allowed = BARE_REQUEST_FRAMING | frozenset(framing or ())
        if m is None or not all(w in allowed for w in _WORDS.findall(folded[:m.start()])):
            return None
        cut = {owner[j] for j in range(m.start(), m.end())}
        rest = "".join(ch for i, ch in enumerate(src) if i not in cut)
        return re.sub(r"\s+", " ", rest).strip(_EDGES)

    def asked_for_the_active(self, text: str, names: "Mapping[str, str]",
                             active: Optional[str]) -> Optional[ActiveAsk]:
        """Did ``text`` ask BY NAME for ``active``, the persona already answering?

        «Transfira para a Gama» sent to Gama herself routes nowhere, and an executor left with it
        reads a message to DELIVER to somebody called Gama. ``None`` when there is no active
        persona, no request, a negated one, or a request for another persona (that one is
        routing's). Otherwise :class:`ActiveAsk`: ``rest`` empty when the request was the whole
        message, else the message with the request that OPENS it taken out and its lead-in
        dropped — an ordinary request to the persona that is answering. A request that does not
        open the message is ``None``: nothing is cut."""
        act = str(active or "").strip().upper()
        if not act or not text:
            return None
        asked = self.explicit_persona_request(text, names)
        if str(asked or "").strip().upper() != act:
            return None
        if self.bare_persona_request(text, names):
            return ActiveAsk(persona_id=act)
        # (a connector before the request — «e então, transfira para a Gama» — is not «bare»; taken
        # out here, it leaves an empty rest, which IS the request alone)
        rest = self.persona_request_removed(text, names, framing=CONNECTOR_WORDS)
        if rest is None:
            return None
        return ActiveAsk(persona_id=act, rest=self._without_lead_ins(rest))

    def _without_lead_ins(self, rest: str) -> str:
        """``rest`` without its lead-ins — taken off until none is left at the start (a connector
        and then an ask addressed to her: «e então, e diga a ela que …»), at most a few times."""
        out = rest.strip(_EDGES)
        for _ in range(4):
            cut = _LEAD_INS.sub("", out, count=1).strip(_EDGES)
            if cut == out:
                break
            out = cut
        # what is left is only connectors («e então» before a request that was the rest): nothing
        if all(w in CONNECTOR_WORDS for w in _WORDS.findall(self._whole(out))):
            return ""
        return out


def _frames_for(name: str) -> "re.Pattern[str]":
    """The union of the request frames for ONE key of the name map."""
    key = re.escape(name.strip().lower())
    return re.compile("|".join(f.format(name=key) for f in REQUEST_FRAMES))


class PersonaRouter:
    """Resolves a turn's persona id from the inbound text over a fixed candidate set.

    :class:`~cogno_persona.selector.PersonaSelector` is the scoring; this is what a host keeps
    around it for every turn. ``base_persona_id`` is who answers when no candidate is a clear match —
    a greeting, an off-topic question, a word too short to route. It has no default, because the
    order of a list says nothing about who receives a stranger: a blank one is a ``ValueError``.
    """

    def __init__(
        self,
        selector: PersonaSelector,
        personas: Sequence[Persona],
        *,
        base_persona_id: str,
        reranker: Optional[Reranker] = None,
    ) -> None:
        if not personas:
            raise ValueError("PersonaRouter needs at least one candidate persona")
        if not (base_persona_id or "").strip():
            raise ValueError("PersonaRouter needs the base persona's id")
        self._selector = selector
        self._personas = list(personas)
        self._base = base_persona_id
        self._reranker = reranker

    @property
    def base_persona_id(self) -> str:
        return self._base

    @property
    def personas(self) -> Sequence[Persona]:
        """The candidate set this router scores over (a host may read ownership from it)."""
        return tuple(self._personas)

    async def route(
        self,
        text: str,
        *,
        current_persona_id: Optional[str] = None,
        restrict_to: Optional[Collection[str]] = None,
        correction_decay: int = 0,
        intent_class: Optional[str] = None,
    ) -> str:
        """Return the persona id that should handle ``text``.

        ``current_persona_id`` biases toward the active persona (conversational inertia);
        ``restrict_to`` limits competition to an identity's allowed personas (N:N); a match below
        the selector threshold falls back to the base persona.
        """
        result = await self._selector.select(
            text,
            self._personas,
            base_persona_id=self._base,
            current_persona_id=current_persona_id,
            correction_decay=correction_decay,
            intent_class=intent_class,
            restrict_to=restrict_to,
            reranker=self._reranker,
        )
        return result.persona_id


__all__ = [
    "Fold",
    "Search",
    "TRANSFER_IMPERATIVES",
    "RETURN_IMPERATIVES",
    "POSSESSIVES",
    "CLAUSE_OPENERS",
    "CLAUSE_START",
    "CONVERSATION_OBJECTS",
    "WANT_VERBS",
    "BARE_REQUEST_FRAMING",
    "CONNECTOR_WORDS",
    "REQUEST_FRAMES",
    "alternation",
    "ActiveAsk",
    "PersonaRequests",
    "PersonaRouter",
]
