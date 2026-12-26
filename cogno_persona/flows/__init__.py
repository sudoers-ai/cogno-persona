"""
cogno_persona.flows — the hand-off chain a conversation follows, and what a company changes in a persona.

Two modules, imported by their path:

* :mod:`cogno_persona.flows.workflows` — a chain of personas that may end in a room of people:
  its shape, the validator that names every reason it refuses, whose chain a contact follows, the
  store ports and the room each company chose for the last step.
* :mod:`cogno_persona.flows.tenant_personas` — one company's own settings for one persona, the
  store port, and the doors that read and write a few of those settings without touching the rest.

Both hold DATA and decide about it. Neither runs a turn, reads the environment or opens a database.
"""
