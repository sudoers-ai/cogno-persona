# Changelog

## Unreleased

### Security

- **A line names an error by its class, never by its text.** `event=frontmatter_parse_failed` and
  `event=meta_parse_failed` carried the text of the exception they caught, and a parser's error
  quotes what it could not read. `error=` is now the exception's class name, as
  `prompt_template_remember_failed` already had it. A test reads every log call and every `raise` of
  the package from its source. It follows an exception into a helper that logs its argument, and
  knows a logger by its other names.

### Added

- **`cogno_persona.prompt_files` — an editable store of prompt files, by category.** The
  `PromptStore` port (`list_prompts`/`get`/`put`/`delete`) with an in-memory adapter and
  `FilePromptStore`, which keeps `<root>/<category>/<filename>` and refuses, on every operation,
  a path that resolves outside its root (the listing leaves it out). The categories are a
  parameter: which groups of prompts a deployment lets somebody edit is the host's answer.
- **`cogno_persona.skills.InMemorySkillConfigStore` — a skill's config beside its switch.**
  `config_of` and `set_config` over the tenant-skill rows: a write MERGES (the keys sent change,
  every other stays) and never creates the row, so configuring a skill cannot switch it on.
- **`cogno_persona.routing` — a request for a persona by name, and the router.**
  `PersonaRequests` reads, without a model, whether a message asks for one of the host's personas
  (`explicit_persona_request`), whether that was the whole message (`bare_persona_request`), what
  is left once it is taken out (`persona_request_removed`), whether it was for the persona already
  answering (`asked_for_the_active`) and which display names it carries (`display_names_said`).
  The request frames and the tables they are built from are Portuguese, English and Spanish
  language data; the name map, the accent fold and the negation-aware search are parameters.
  `PersonaRouter` keeps the candidates and the base around a `PersonaSelector`; the base, who
  answers when no candidate is a clear match, is a required argument.
- **`cogno_persona.prompt_templates` — the template behind a prompt's digest.** The
  `PromptTemplateStore` port (tenant-scoped, content-addressed: `check_addressed` refuses a text
  that is not the one behind its digest) with an in-memory adapter; `TemplateRecorder`, the
  best-effort and throttled writer a host runs inside a turn; and `prompt_provenance`, why a turn
  carries no label. The digest is a parameter: it must be the function that labelled the turn.
  New event `prompt_template_remember_failed` (WARNING), with the exception's class and never its
  text.
- **`cogno_persona.scope_lexicon` — whether a message speaks a vocabulary the persona owns.**
  `ScopeLexicon` answers, without a model, whether the relevance guard may be skipped
  (`skip_scope_for_domain`, with a tolerance for two kinds of typo; `skip_scope_for_skill`),
  whether a match is strong enough to name a persona to the contact (`offer_grade_match`) and
  whether anything the turn can reach serves the request (`in_reach_of_this_turn`). The stems, the
  ambiguous words, the anchor, the catalogue and the accent fold are parameters.
- **`cogno_persona.scope_compose` — a turn's scope as the composition of its capabilities.**
  `ScopeTextDir` loads one scope text per capability, `split_contributions` decides which add
  something to the base, `compose_definition` joins them, and `render_tenant_facts` renders what
  the tenant published (titles, section headings, catalogue items, each with a ceiling and a count
  of what was left out). `contribution_record` and `digest_record` put ids, lengths and digests in
  a trace, never the text. Every sentence a model reads (`union_rule`, `mark`, `FactsWording`) is
  a parameter with no default, and so are the digest and `sanitize`, the host's prompt guard, which
  every string of the tenant's goes through before it reaches the block.
- **`cogno_persona.flows.workflows`: the chain of hand-offs a conversation follows, as data.** A
  `Workflow` is the header and its `WorkflowStep` rows are the steps: personas, and at the end, if the
  company wants, a room of people. `validate_workflow` answers every reason it refuses, out of a closed
  list, and never raises over a step of the wrong types; the longest prompt and how many hand-offs a
  chain may allow are required arguments. `effective_workflow_id` says whose chain a contact follows:
  their own, or the company's base one for the `roles` the host names (capitals and the spaces around a
  role make no difference). `WorkflowStore` holds a company's chains and the shared ones
  (`GLOBAL_SCOPE`), which a read reaches after the company's own; `WorkflowGroupStore` holds the room
  each company chose. `step_group_ref` and `resolve_step_groups` answer which room takes over; a choice
  that cannot be read is no room, never the one written on the step. In-memory stores of both. New
  event `flow_group_read_failed` (WARNING), with the exception's class and never its text.
- **`cogno_persona.flows.tenant_personas`: one company's own settings for one persona.** The
  `TenantPersona` row, the `TenantPersonaStore` port with an in-memory default, and the doors that change
  a few fields and keep the rest: `set_persona_faces` (does the persona speak in a group without being
  called) and `set_engage_texts` (the company's own words for the lines it uses there). No door creates
  a row, a switch takes a boolean and nothing else, and a row the store answers for another company is
  neither read nor written back. Which lines can be written, their defaults and what is refused are the
  host's, given as `LineRules`.
- **`cogno_persona.contact.access`: whose data a call is about, and who asks.** A `ContactAccess` is the
  first argument of whatever reads, writes or forgets a stored record: a company, a person, a role and the
  host's rule. Only a literal `True` of that rule is a yes; an empty id, a missing rule and one that raises
  are `ContactRefused`, with a reason out of a closed list and no id in it.
- **`cogno_persona.contact.memo`: the private note about a person, and the topics they enjoy.** A
  `ContactRecord` holds what the team wrote and what an agent learned. `contact_memo_of` and
  `contact_affinity_of` read the parts a turn may read: `room` is a required argument, what was said in
  private never appears in a group, and what was said in one group never appears in another. The person's
  own private chat is named, `PRIVATE_CHAT`, and `None` is refused. The prompt guard is a required argument
  too: `contact_block` renders nothing without one, keeps the host's words byte for byte, and a text can
  neither close its own fence nor forge the header. `redact_memo_in_reply` cuts the clause of a reply that
  repeats the note, compares again what is left, never leaves half of an amount, an hour or an address
  behind, and gives back no reply it could not check.
- **`cogno_persona.contact.records`: the store of it, and forgetting a person.** The `ContactRecordStore`
  port with an in-memory default. `read_record` answers a `Reading`, and `write_record` writes inside
  `RecordLimits` and only while that `Reading` holds: who read before a person was forgotten, even if there
  was nothing to read, writes nothing after. `forget_person` deletes, reads again, and answers a
  `Forgotten`, which is true only when it is `complete`: the parts that were removed, and each one that was
  not, or that nobody could confirm, with its reason.
- **`cogno_persona.contact.profile`: how a person writes, as closed values.** `profile_of` and
  `suggest_trait` read a person's own messages without a model, and answer no word of theirs. The numbers,
  the marks of the language (`PORTUGUESE_MARKS` is included) and the table of traits are `ProfileRules`.
- **`cogno_persona.contact.attention`: how often a person comes, and whether they come back.**
  `compute_attention` over days, and `build_attention_profile`, a closed response that refuses the
  activity of somebody else and the ids that are no person's.

## 0.1.2 — 2026-12-15

### Added

- **`cogno_persona.skills` — group access, the mirror of guest access.** `SkillInfo` gains
  `group_capable`/`group_by_default`, the same two-question split as its guest pair (does the
  room toggle EXIST, and where does the seed leave it), both defaulting open. `TenantSkill`
  gains `can_group`, TRISTATE unlike `can_guest`: `None` inherits the catalog's
  `group_by_default`, `True`/`False` override it — an unset decision must stay distinguishable
  from an explicit "closed" because the inherited default can change under it. `enable` takes an
  optional `can_group` and, left unset, KEEPS the stored decision, so flipping `can_guest` does
  not silently erase it; `disable` keeps it for the same reason it keeps `can_guest`. The
  meaning of a group room, and which role may reach a skill in one, stay the host's.

## 0.1.1 — 2026-11-06

### Added

- **`cogno_persona.skills` — the skill declaration layer, mechanism only.** `SkillInfo` +
  `skill_tier`/`SKILL_TIERS` (a catalog row and its ONE gating class, read as a single value
  rather than three booleans — a row carrying both `is_default` and `is_premium` gates in
  opposite directions and is a mistake, not an "either"), `TenantSkill` + `TenantSkillStore`
  (per-`(tenant, skill)` enablement) and `CORE_SCOPE` + `PersonaSkillStore` (persona↔skill
  bindings, `scope=""` global and `scope=<tenant>` per tenant), each with a zero-dependency
  in-memory default — the same seam `PersonaStore` uses. **The catalog is the host's**: which
  skills exist, what they cost, which plan grants them and which role may reach them never
  arrive here, exactly as `capabilities` takes the table as a parameter.

  Two rules travel with the ports because each was got wrong by a caller that had re-derived it
  alone. **A row survives being switched off** (`TenantSkill.enabled`): deleting on disable made
  "the admin turned this off" and "this was never seeded" the same state, so no backfill could
  tell them apart — three attempts produced three different production defects. **A full sync of
  the empty set is a full delete** (`refuses_clear` + `PersonaSkillClearRefused`): an admin panel
  that loaded a persona's bindings lazily and saved from another tab posted the set it had never
  read, and five live bindings went to zero under a green toast. The refusal is a pure function
  at the one waist every writer passes, and a caller that MEANT to clear says so.


- **`Persona.domains` — the subject a persona OWNS, declared.** A list in the perception
  layer's closed domain vocabulary (cogno-anima `NER_KNOWLEDGE_DOMAINS`), plus the derived
  `owned_domains` set for the membership test every consumer makes. Nothing in this lib acts
  on it: a host asking *"who owns this turn's domain?"* reads the field.

  **Declared, not derived from `allowed_modules`.** Ownership was first inferred from the tool
  binding, and that inference only holds for a persona that HAS a vertical: a prompts-only
  persona — one that interviews, sells or advises for a living — binds no module, owned nothing
  under the derived rule, and could therefore never be the target of a domain hand-over.
  Measured on a live turn: a request squarely inside such a persona's subject resolved to no
  owner at all, so the only way to reach it was to say its name.

  Values are normalised at the door (upper-cased, trimmed, de-duplicated, order kept) so
  `domains` and `owned_domains` can never disagree and a hand-written manifest compares equal
  to one an admin UI wrote; a bare string is not exploded into characters. NOT validated
  against the closed list here — this lib declares and does not perceive, so it takes no
  dependency on cogno-anima to hold a string — and two personas claiming the same domain is
  not refused: the arbitration is the host's catalogue question.

- **`cogno_persona.capabilities` — the capability engine.** A *capability* is a group of
  tools with a purpose and a way of composing them; it is declared as data
  (`Capability`, with one or more `(requires, text)` variants) and assembled into the
  block a persona's execution prompt carries. Five pieces: `validate` (structural laws —
  one heading per capability, no unreachable variant, no bridge over a tool no part
  requires), `emitting_capabilities` (fold the host's gates; a composed capability rides
  its parts' gates), `select_variant` (the strongest text the turn's tool surface
  honours — a masked tool degrades a block to a weaker AUTHORED text instead of dropping
  it), `render_capabilities` (assembly, plus `rendered` and `unavailable`).
  Exported at the package root, `validate` as `validate_capabilities`.

  The defect it removes: **a prompt that commands a tool the turn withholds** — it orders
  the model not to answer on its own and gives it nothing to call. A variant renders only
  when `requires ⊆ offered`; when none fits, `unavailable` reports what it would have
  taken, which is the fact a judge needs to tell *"there was no tool"* from *"there was a
  tool and it went unused"*.

  **The engine ships here; the TABLE does not.** Nothing in the module knows a
  capability's name, family, purpose or text — those are the host's product content, and
  every gate (`wired`/`emitting`/`offered`) is an answer the host passes in. Extracted
  from the reference host, whose rendered prompt blocks are byte-identical across the
  move.

## 0.1.0 — 2026-07-25

First public release on PyPI.

The prompt store for who a Cogno agent IS — a typed Persona (scope/execution/limits/voice prompts + by-name module binding + custom rules), version-aware loader, retrieval store, embedding selector, and pure prompt composition. Infra-agnostic, host-injected.
