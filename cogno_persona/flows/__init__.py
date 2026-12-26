"""
cogno_persona.flows — the hand-off chain a conversation follows.

One module, imported by its path:

* :mod:`cogno_persona.flows.workflows` — a chain of personas that may end in a room of people:
  its shape, the validator that names every reason it refuses, whose chain a contact follows, the
  store ports and the room each company chose for the last step.

It holds DATA and decides about it. It runs no turn, reads no environment and opens no database.
"""
