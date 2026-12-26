"""
cogno_persona.contact — what a company remembers about one person, and who may read it.

Five modules, imported by their path:

* :mod:`cogno_persona.contact.access` — the company, the person and the role behind every call: the first
  argument of whatever reads, writes or forgets something about somebody.
* :mod:`cogno_persona.contact.memo` — the private note about a person and the topics they enjoy: which
  parts a turn may read, the block a prompt carries, and the cut that keeps the note out of a reply.
* :mod:`cogno_persona.contact.records` — the store port, its limits, and forgetting a person.
* :mod:`cogno_persona.contact.profile` — how a person writes, as closed values with no word of theirs.
* :mod:`cogno_persona.contact.attention` — how often they come, and whether they come back.

None of them runs a turn, calls a model, reads the environment or writes a log line.
"""
