# Logging in cogno-persona

This library follows the Cogno house rule: **libraries emit, the host configures.**

- Each module does `logger = logging.getLogger(__name__)` and emits lazy
  `key=value` messages. The library installs **no** handlers/formatters and never
  calls `basicConfig`.
- The host attaches its handler and sets the level per package, e.g.
  `logging.getLogger("cogno_persona").setLevel(logging.INFO)`.

## Level policy
- **ERROR** — never emitted. `load_persona` raises `FileNotFoundError` for a
  missing manifest; the host decides how to surface it.
- **WARNING** — recoverable load issues: prompt file missing, a requested version
  not found / its file missing, a malformed `_meta.json`, or a frontmatter parse
  failure. The loader degrades gracefully (default file / empty string). Also a prompt
  template that could not be stored: the turn goes on, and the next one retries. And the
  room a company chose for a hand-off, when its store cannot say: that step has no room.
- **INFO** — `event=prompt_versioned` when a non-default prompt version resolves.
- **DEBUG** — none.

## What gets logged
- `cogno_persona.loader` — INFO `event=prompt_versioned`; WARNING
  `event=prompt_missing|version_unknown|version_file_missing|meta_parse_failed|frontmatter_parse_failed`.
  The two `*_parse_failed` lines carry `error` = the exception's class: a parser's error quotes
  what it could not read, and here that is a prompt file.
- `cogno_persona.prompt_templates` — WARNING `event=prompt_template_remember_failed`
  (`tenant`, `layer`, `sha`, `error` = the exception's class). The exception's TEXT is left
  out on purpose: a database error quotes the row it refused, and here that row is the prompt.
- `cogno_persona.flows.workflows` — WARNING `event=flow_group_read_failed` (`error` = the
  exception's class), once for each step that could not be read.
- `cogno_persona.{types,store,selector,compose,prompt_files,routing,scope_lexicon,scope_compose,flows.tenant_personas}` — nothing.
- `cogno_persona.contact.{access,memo,records,profile,attention}` — nothing: all of it is about a person.
  A store that fails while a person is being forgotten is in the answer (`Unremoved.error`, the
  exception's class), for the host to log.

Prompt **bodies** are never logged (only file names / version labels / counts), and neither is the
text of any exception. `tests/unit/test_no_foreign_text_in_logs.py` reads every log call and every
`raise` of the package from its source and refuses one that carries it.
`tests/unit/test_logging_doc_lists_every_event.py` compares the events of this page with the ones
the package writes, in both directions.
