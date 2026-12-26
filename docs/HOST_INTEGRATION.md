# Host integration — cogno-persona

cogno-persona models **who an agent is** (prompts + binding + rules). It does not
talk to your DB, run tools, or read the environment — the host owns all of that and
injects personas into the cogno-anima pipeline. This guide shows the seams.

## 1. Where personas live

Two options, both behind the `PersonaStore` port (`async get(id)` / `async list()`):

- **From disk** — a directory of persona subdirectories, each with a `persona.json`
  manifest and `system.txt` / `scope.txt` / `limits.txt` / `voice.txt`:

  ```
  personas/
    SECRETARY/   persona.json  system.txt  scope.txt  limits.txt  voice.txt
    VETERINARY/  persona.json  system.txt  …  voice_meta.json   # optional versions
  ```
  ```python
  from cogno_persona import FilePersonaStore
  store = FilePersonaStore("personas/")
  ```

- **From your DB** — implement the port over your tables (the parent's
  `tenant_personas` columns map directly: `persona_id`, `description`,
  `mcp_module` → `allowed_modules`, `custom_rules`, `is_text_only` → `text_only`):

  ```python
  class CoreDBPersonaStore:
      def __init__(self, db, tenant_id): ...
      async def get(self, persona_id):
          row = await self._db.get_persona(self._tenant_id, persona_id)
          return Persona(persona_id=row["persona_id"], description=row["description"],
                         allowed_modules=[row["mcp_module"]] if row["mcp_module"] else [],
                         domains=row.get("domains") or [],       # the subject it OWNS (§5-bis)
                         custom_rules=row.get("custom_rules", ""),
                         text_only=row.get("is_text_only", False),
                         prompts=load_persona_prompts(row)) or None
      async def list(self): ...
  ```

## 2. Selecting the active persona

For a multi-persona tenant, route the user's query to a specialist by embedding.
The host owns the embedder (and its cache) and the candidate list:

```python
from cogno_persona import PersonaSelector

selector = PersonaSelector(embedder, threshold=0.25)   # cogno-synapse Embedder

result = await selector.select(
    query=user_text,
    candidates=await store.list(),
    base_persona_id="SECRETARY",          # fallback when nothing clears threshold
    current_persona_id=session.active,    # conversational inertia
    apply_base_penalty=(intent_class in {"ACTION_REQUEST", "INFORMATION_REQUEST"}),
    correction_decay=prior_superego_rejections,
)
active = await store.get(result.persona_id)
```

**Caching embeddings:** re-embedding every description per turn is wasteful. Either
wrap the embedder in `cogno_synapse.CachingEmbedder`, or precompute once and pass
`candidate_vectors={persona_id: vec}` to `select()`. The selector itself is a pure
function of its inputs — the TTL cache the parent kept per tenant is your job.

## 2b. A persona asked for by name

Similarity is a guess; a request by name is not. Read it first, and let it win:

```python
from cogno_persona import PersonaRequests

requests = PersonaRequests(fold=fold, search=search_unnegated)      # one instance per process

asked = requests.explicit_persona_request(user_text, names)
if asked and asked in reachable:                                    # YOUR access check
    active = asked
```

What you pass in:

- **`fold(text) -> str`** — your accent fold: lower-case, no accents, an ASCII apostrophe. It is
  also called one character at a time, so it must not trim or collapse blanks.
- **`search(patterns, folded) -> bool`** — a search that skips a negated match («não quero falar
  com a Gama» asks for nobody). Use the one your other matchers use: two of them that disagree
  about what a negation is will route a contact who just declined.
- **`names`** — `{folded name: persona_id}`: display names, ids, role words, and what a contact
  calls your front desk. A name that is not in the map is never a request.

What you do with the answer is yours: whether the identity may reach that persona, what to say
when it may not, and what to say to a contact who asked for whoever is already answering
(`asked_for_the_active` returns the fact and what else the message asked, never a sentence).

`display_names_said(text, names, roster, roles=…)` is the weaker question — whose name does the
text carry? — for a host that hands work over without a request frame.

## 3. Composing prompts for the pipeline

Build the four prompts and hand them to the anima stages. `compose_prompt` does the
*pure* part (base + slot + mandatory custom rules + `{placeholder}` substitution);
append any host-specific sections yourself.

```python
from cogno_persona import compose_prompt

ctx = {"tenant_name": tenant.name, "identity_label": user.label}

system_prompt = compose_prompt(active, "system", base=GLOBAL_RULES, context=ctx)
scope_prompt  = compose_prompt(active, "scope",  context=ctx)
limits_prompt = compose_prompt(active, "limits", context=ctx)
voice_prompt  = compose_prompt(active, "voice",  context=ctx)

# host-specific tails the lib deliberately omits:
if channel in ("whatsapp", "telegram"):
    system_prompt += MOBILE_BREVITY_BLOCK
if force_language:
    voice_prompt += f"\n\n[[ Respond strictly in {force_language}. ]]"

# inject into the pipeline:
await ego.process(ctx_obj, backend, dispatcher, system_prompt=system_prompt)
await superego.check_input_scope(ctx_obj, backend, scope_prompt=scope_prompt)
await superego.evaluate(ctx_obj, backend, limits_prompt=limits_prompt)
await superego.voice(ctx_obj, backend, voice_prompt=voice_prompt)
```

## 3a. Skipping the relevance guard on the persona's own vocabulary

The guard is a cost gate that reads one message out of context, and its expensive mistake is
refusing a customer. `ScopeLexicon` decides the easy cases before it, over tables you own:

```python
from cogno_persona import ScopeLexicon

LEXICON = ScopeLexicon(fold=fold, patterns=STEMS, weak_terms=AMBIGUOUS, anchor=MONEY,
                       catalog=SKILLS_CATALOG)

if (LEXICON.skip_scope_for_domain(user_text, active.allowed_modules)
        or LEXICON.skip_scope_for_skill(user_text, skills_offered_this_turn)):
    scope_prompt = ""                                   # in scope: the guard is not asked
```

- Write the stems the way `fold` leaves the text (lower-case, no accents). Before adding one, run
  `typo_hit` and an exact search over messages you already have: a stem that is also a common word
  belongs in `weak_terms`.
- A skill's vocabulary is its catalogue NAME, so name skills in the language your contacts write.
- `in_reach_of_this_turn` is the same tables read for their *no*: hand its `False` to whatever
  judges the reply, and "I can't do that" stops looking like a tool left unused.

### …and composing the slot it reads when it is asked

`compose_prompt(active, "scope")` is the definition of ONE capability. Join the others the turn
holds, then the facts, in that order:

```python
from cogno_persona import (FactsWording, ScopeTextDir, compose_definition, contribution_record,
                           digest_record, render, render_tenant_facts, scope_with_the_facts,
                           split_contributions)
from cogno_persona.scope_compose import (SCOPE_BASE_KEY, SCOPE_CONTRIBUTIONS_KEY,
                                         SCOPE_DROPPED_KEY, SCOPE_PROMPT_KEY)

SKILL_SCOPES = ScopeTextDir(PACKAGE / "prompts" / "scope")                    # <id>.txt
MODULE_SCOPES = ScopeTextDir(VERTICALS, "{id}/prompts/scope.txt")             # one per package

found = [MODULE_SCOPES.contribution(m) for m in active.allowed_modules]
found += [SKILL_SCOPES.contribution(s) for s in skills_offered_this_turn]
safe = {key: guard(str(value)) for key, value in ctx.items()}                 # YOUR prompt guard
found = [c.rendered(render(c.text, safe)) for c in found if c]                # placeholders first
kept, dropped = split_contributions(scope_prompt, found)

meta[SCOPE_BASE_KEY] = digest_record(scope_prompt, digest=digest)
meta[SCOPE_CONTRIBUTIONS_KEY] = contribution_record(kept, digest=digest)
meta[SCOPE_DROPPED_KEY] = contribution_record(dropped, digest=digest)
scope_prompt = compose_definition(scope_prompt, [c.text for c in kept],
                                  union_rule=UNION_RULE, mark=MARK)
scope_prompt = scope_with_the_facts(
    scope_prompt, render_tenant_facts(corpus_name, titles, catalog_names, wording=FACTS,
                                      sanitize=guard))
meta[SCOPE_PROMPT_KEY] = digest_record(scope_prompt, digest=digest)           # after the LAST step
```

- `UNION_RULE`, `MARK` and `FACTS` are prompt text: write them, and measure them on the model that
  reads them. If the stage that receives this slot looks for a heading, use that heading as
  `FactsWording.header`.
- The corpus name, titles, headings and item names are the tenant's text, and `sanitize` is required:
  the renderer passes each through it, on one line and before the ceilings. The library ships no guard
  of its own. Pass the function that neutralises your prompt's markers in any other third-party text
  (a host on `cogno_anima` passes its prompt guard), and give `facts_section_count` the same one.
  `lambda text: text` renders them as they came; use it only for text already sanitized.
- An empty `scope_prompt` means the guard was skipped. Every step here leaves it empty.

## 3b. Appending capabilities to the execution prompt

The execution prompt says *who the agent is*; a **capability** block says *what it may
do this turn, and how*. Declare your capabilities as data and let the engine assemble
the block — it renders a variant only when every tool that variant's text names is on
the turn's real tool surface, which is what stops a prompt commanding a tool the turn
withholds.

```python
from cogno_persona import (Capability, emitting_capabilities, render_capabilities,
                           validate_capabilities)

CAPABILITIES = (Capability(...), ...)          # YOUR table — product content
errors = validate_capabilities(CAPABILITIES)   # fail the import, loudly, if malformed
if errors:
    raise ValueError("; ".join(errors))

# 1. gates — YOUR answers: what the deployment was built with, what this turn offers
caps = emitting_capabilities(CAPABILITIES, wired=families_wired, emitting=families_offered)

# 2. selection + assembly, against the REAL surface (RBAC-scoped, read-only-masked, …)
out = render_capabilities(caps, offered=tool_names_on_the_dispatcher)

system_prompt = f"{system_prompt}\n\n{out.text}" if out.text else system_prompt
trace["capabilities"] = out.rendered            # what this turn was told it could do
judge_metadata["unavailable"] = [               # …and what it had no tool for
    {"capability": m.capability, "missing": list(m.missing)} for m in out.unavailable]
```

Three things stay yours by design:

- **the table** — which capabilities exist, their families, their prompt text;
- **the gates** — `wired`/`emitting`/`offered` are answers, computed from your wiring,
  your RBAC and your dispatcher. The engine never reads a gate, and a gate never reads
  the table;
- **the tail** — `render_capabilities(..., suffixes={"name": text})` appends per-turn
  data the static table cannot hold (a list of what is reachable right now, say).

Give `unavailable` to whatever judges the reply. Without it a judge cannot tell *"there
was no tool"* from *"there was a tool and it went unused"* — both look like *(no tools
executed)*, and only one of them makes *"I can't do that"* an honest answer.

## 4. Versioning prompts

Drop a `<name>_meta.json` next to a prompt to A/B or roll back without renaming:

```json
{ "current": "voice.txt",
  "versions": { "v1": {"file": "voice_v1.txt"}, "v2": {"file": "voice.txt"} } }
```

Pin a version per request (`load_persona(dir, version="v1")`,
`FilePersonaStore(root, version="v1")`) and introspect with `list_versions` /
`current_version`.

### Which prompt was this deployment running?

If your turns carry a digest per prompt layer, keep the TEMPLATE behind each digest. Digest and
store the slot text with the tenant's configuration filled in and the contact placeholders left
literal, never what the model received:

```python
from cogno_persona import PROMPT_PROVENANCE, TemplateRecorder, prompt_provenance

recorder = TemplateRecorder(your_prompt_template_store)             # one per process
await recorder.remember_all(tenant_id, {layer: (digest(t), t) for layer, t in templates.items()})
trace[PROMPT_PROVENANCE] = prompt_provenance(digests, system_prompt)
```

Your adapter calls `check_addressed(layer, sha, text, digest=digest)` before it writes and keeps
two rules: the text, the layer and `first_seen` are the first sighting's, and `last_seen` only
moves forward. Use one digest function everywhere — a label two layers compute differently
compares nothing.

## 5. The binding is by name (persona ≠ praxis)

`allowed_modules` is an opaque list of **names** (e.g. `["veterinary"]`). cogno-persona
never imports or runs them. The host resolves each name into a `ToolDispatcher` for
the EGO. This keeps the light declaration lib decoupled from the heavy,
infra-bound execution layer (cogno-praxis).

## 5-bis. The domain a persona OWNS is DECLARED

`domains` is the subject matter a persona owns, in the perception layer's closed domain
vocabulary (cogno-anima `NER_KNOWLEDGE_DOMAINS` — the same values the NER answers), so a
host that wants to hand a turn to a specialist can join the two halves:

```python
turn_domain = ctx.intent.domains[0]                      # what the NER answered
owners = [p for p in candidates if turn_domain in p.owned_domains]
```

**It is declared, not derived from `allowed_modules`.** Deriving ownership from the tool
binding is only true of a persona that HAS a vertical: a prompts-only persona — one that
interviews, sells or advises for a living — binds no module and would own nothing, so it
could never be a hand-over target and the only way to reach it is to say its name.

Two things this lib deliberately does not do with the field, both because it cannot:
**it does not validate** the values against the closed list (cogno-persona declares and
does not perceive; it takes no dependency on cogno-anima to hold a string), and **it does
not arbitrate** two personas claiming the same domain — that is your catalogue's question,
and a lib refusing a host's catalogue over a rule only the host can state would be the
wrong layer saying no.

## 5-ter. A chain of hand-offs, and a company's own row of a persona

`cogno_persona.flows` has three ports for what you keep in your database. Implement them over it; the
in-memory stores are for tests and development.

**`WorkflowStore`** — a header and its steps, keyed by `(tenant_id, workflow_id)`.

- `save` replaces every step in ONE transaction. Call `check_steps_belong(wf, steps)` before it opens.
- `get` reads the company's own row first, then the row of `GLOBAL_SCOPE`, and nothing for an empty
  company id. `list` is one scope only.
- A row of `GLOBAL_SCOPE` is read by every company, so only whoever runs the deployment may write one.
  The library cannot know who is asking: check it at your route, and use `is_global_workflow_id` to keep
  a shared id out of the doors that edit a company's own rows.
- Validate before you save. `validate_workflow(wf, steps, longest_prompt=…, handoffs=(fewest, most))`
  reads the shape; whether a persona exists and a room is the company's are yours to check. For a shared
  chain, a step of people has no room to validate: hand the validator a copy with a placeholder in
  `group_ref`, and save the step without one.

**`WorkflowGroupStore`** — the room each company chose, keyed by `(tenant_id, workflow_id, position)`.

- `get_ref` answers `None` only when nothing was chosen, and then the room written on the company's own
  step is used, if there is one. It RAISES when it cannot tell: the step has no room, not even the one
  written on it, and `flow_group_read_failed` is logged. That line is what tells a failed read from a
  room nobody chose: `without_room` below lists both.
- `delete_workflow` forgets every company's choice and is for a shared chain that is being deleted. For a
  company's own chain call `delete_workflow_for_tenant`.

On a turn, resolve once and pass the result on: every reader of `step.group_ref` reads the resolved step.

```python
wid = effective_workflow_id(identity, tenant, roles=("VISITOR",))
if wid:
    wf, steps = await workflows.get(tenant_id, wid)
    steps, without_room = await resolve_step_groups(rooms, tenant_id, wid, steps)
    # wf is None: there is no such chain any more.
    # without_room: the steps of people that have no room now. Hand no conversation to them.
```

`roles` names the contacts who enter by the company's base chain, and capitals make no difference. A role
that is missing or unknown is in none of them: pass `role_of=` if you read such a contact as a visitor.

`handoff_prompt` is text a company wrote. Put it in a prompt only through your prompt guard.

**`TenantPersonaStore`** — the row a company keeps beside a persona of your catalogue. `upsert` writes the
WHOLE row, so a form that saves it must send every field. `learning_rows` and `write_learning` are apart
for that reason: a save of the form cannot erase them. `set_persona_faces` and `set_engage_texts` read the
row, change their fields and write it back, with no lock between the two: the last writer wins.

Some lines of a prompt may be written by the company in its own words. Which ones is yours to say, as
`LineRules`:

```python
rules = LineRules(defaults={"greeting": "Say hello."}, after={"greeting": ""}, max_chars=500,
                  own=your_reader_of_stored_lines, merge=your_validator_and_merger)
view = await set_engage_texts(store, tenant_id, persona_id, {"greeting": "Say good morning."}, rules=rules)
```

`merge` is where a line is refused, one longer than `max_chars` included: the library only repeats that
number for your screen. Raise an error of your own that carries a reason, never the line.

## 5-quater. What you remember about one person

Whatever reads, writes or forgets a stored record in `cogno_persona.contact` starts with a `ContactAccess`:

```python
access = ContactAccess(row.tenant_id, row.person_id, role,
                       allows=lambda role, action: action in RULE.get(role, ()))
```

- The company and the person are those of the row you read for THIS turn or request, never fixed values: the
  library compares them with the record, and a pair that is always the same makes that comparison say nothing.
- `action` is `"read"`, `"write"` or `"forget"`. Answer a boolean out of your real rule: a `1`, a text or a
  coroutine is a refusal, and `lambda role, action: True` is a check that nobody made.
- A turn that reads the memo to answer the contact is a role too: give it a name of its own, that may read
  and not forget. A refusal is a `ContactRefused`; catch it where you turn it into a status code.

**`ContactRecordStore`** — one record per `(tenant_id, person_id)`, and a forgetting mark.

- `get` answers `None` when nothing is kept, and RAISES when it cannot tell. What a method raises reaches
  you as a `ContactStoreError` with its class and no text, because a database error quotes the row: log the
  rest inside your adapter, if your policy lets you.
- `forget_mark` is a whole number that every `delete` makes larger, one with nothing to delete included. One
  counter for each company is enough, and then nothing that is left names who was forgotten.
- `replace(before, after, mark=…)` is ONE transaction of your database: it writes only while the row still
  equals `before` and the mark is still `mark`. Lock the row of the mark (`SELECT … FOR SHARE`) before you
  write: a check without the lock lets a `delete` pass between the two.
- `delete` removes every part and moves the mark, in one transaction, the mark first. If the record is some
  columns of a bigger row, clear them all; `get` must then answer `None`.

**A turn.** Read once, then ask for the text of this place:

```python
kept = await read_record(access, store)
place = PRIVATE_CHAT if turn.is_private else turn.room_id
memo = contact_memo_of(access, kept.record, room=place, guard=your_prompt_guard, max_chars=4000,
                       group_use=company_allows_group_learning)
prompt += contact_block(memo, wording=YOUR_WORDING, guard=your_prompt_guard, max_chars=4000)
```

- `PRIVATE_CHAT` says "this is the person's own private chat", and opens everything they said in private.
  Pass it only when you know that the turn is one. On a group turn pass the room's id: when the channel did
  not name it, `None` is refused (`no_room`) and `""` reads nothing.
- A prompt that is read by somebody else (a task that writes to a group, or to a third person) takes no memo
  of whoever asked for it: leave the block out.
- `linked=` takes the records of the same person under their other ids, each with its own id. Only you know
  that two ids are one person; link them after the person proved it, never because two names look alike.
- `guarded_when_rendered` is a guard that guards nothing, for a renderer of your own that guards later.
  `contact_block` refuses it.
- The words of the header in `YOUR_WORDING` are taken out of the memo, so that it cannot open a block of its
  own. Make it a line that nobody writes in a note.
- Keep `memo` for the way out. `redact_memo_in_reply(reply, memo, quoted=…, fallback=…, min_words_left=…)`
  is the last thing that touches the reply. `NoteCheckError` means that the reply was not checked: do not
  send it.
- `stored_memo`, `team_affinity`, `learned_items` and `learned_texts` are for a screen or a trace: they ask
  who is asking, and they neither cut nor guard.

**Writing and learning.** Read, decide, and write over what you read:

```python
kept = await read_record(access, store)                  # BEFORE the model is called
new = your_new_record(kept.record)                       # it may take seconds
done = await write_record(access, store, new, before=kept, limits=YOUR_LIMITS)
```

`False` means that nothing was written: somebody else wrote, or the mark moved. Read again and decide again,
and do not learn again from what was said before the new reading: the person may have asked you to forget it.
Nothing here writes an item by itself. `learns_from_groups(record)` answers whether the person may be learned
from in a group; ask it before you call a model.

**Forgetting.** `forget_person` answers a `Forgotten`, and only a `complete` one is true:

| `state` | What it means | What to do |
|---|---|---|
| `complete` | the delete ended well and nothing is there | tell the person it is done |
| `unconfirmed` | the delete raised, or the store could not be read afterwards | say it is not done yet, and try again |
| `incomplete` | something is still there: `not_removed` names each part and why | the same, and look at the store |

It covers this record. What you derive and store on your side (a computed profile, a summary, a log) is yours
to forget, and so is the same person under another id.

**`profile` and `attention`** compute and store nothing. Give each `WrittenMessage` the company and the
person of its row: a message of somebody else in the list is not counted. A fold of yours that raises is a
`HostFunctionError`, with the class of the error and no word of the message.

## 6. What cogno-persona does NOT do (host)

- **DB/cache** for personas (you implement `PersonaStore`).
- **Embedding** and its caching/TTL (you inject the embedder).
- **Tool execution / MCP / RBAC** — that is praxis + the EGO dispatcher.
- **The capability TABLE** — the engine assembles blocks; which capabilities exist,
  what they say and which gates they ride are yours.
- **Your names, your vocabulary, your sentences** — the name map a request is read against, the
  stems and skill names of the scope lexicon, the words of the scope composition, and every
  fixed reply.
- **Channel brevity, language pins, correction feedback, UI manuals** — append to
  the composed prompts yourself.
- **Reading env / `COGNO_*` vars** — pass values via `context=` / constructor args.
