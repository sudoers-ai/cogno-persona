"""No log line, and no error this package raises, carries the text of somebody else's exception.

A parser's error quotes what it could not read, and a store's the row it refused: here that is a
prompt, or a tenant's row. So a line names the exception's CLASS. Never ``str``, ``repr``, ``args``
or the object itself: a structured handler may serialise a record's arguments on its own.

Two halves, because neither is enough alone:

* **the source half** parses every module of the package and refuses a log call, or the building of
  an error, that reads a caught exception for more than its class. It has no allow-list: a line that
  would need one is a line to write differently;
* **the behaviour half** makes a fake dependency raise an error whose text holds a made-up secret,
  one case per line, and looks for the secret in everything a handler can print. Each case must
  PRODUCE its line: an absence over a line that never ran proves nothing.
"""

from __future__ import annotations

import ast
import json
import logging
import sys
import textwrap
import types as pytypes
from pathlib import Path

import pytest

import cogno_persona
from cogno_persona import loader
from cogno_persona.prompt_templates import TemplateRecorder

PKG = Path(cogno_persona.__file__).parent

# ── the source half ───────────────────────────────────────────────────────────────────────────

_LEVELS = {"debug", "info", "warning", "warn", "error", "exception", "critical", "fatal", "log"}
#: What may be read of a caught exception: its class, and a test on it.
_SAFE_CALLS = {"type", "isinstance"}
#: Parameters that hold an exception by name, when no annotation says so.
_EXCEPTION_PARAMETERS = {"exc", "err", "error", "exception"}
_Function = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_Binding = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr, ast.For, ast.AsyncFor,
            ast.comprehension)


def _called(node: ast.AST) -> str:
    """The last name of what a call calls: ``warning`` for ``log.warning(...)``."""
    func = getattr(node, "func", None)
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _reads(node: ast.AST, tainted: "set[str]") -> bool:
    """Does ``node`` read a caught exception for more than its class?"""
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_CALLS:
            return False
        name = _called(node)
        if name in ("format_exc", "exc_info") or (name == "exception" and not node.args):
            return True                       # traceback.format_exc(), sys.exc_info(), task.exception()
    if isinstance(node, (ast.Name, ast.Attribute)) and ast.unparse(node) in tainted:
        return True
    return any(_reads(child, tainted) for child in ast.iter_child_nodes(node))


def _bound(target: "ast.AST | None") -> "set[str]":
    """The names an assignment to ``target`` writes: ``self.last`` is one, ``self`` is not."""
    if isinstance(target, (ast.Name, ast.Attribute)):
        return {ast.unparse(target)}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_bound(t) for t in target.elts))
    return _bound(getattr(target, "value", None)) if target is not None else set()


def _tainted(scope: "list[ast.AST]") -> "set[str]":
    """The names of ``scope`` that hold an exception, or something made out of one."""
    nodes = [node for top in scope for node in ast.walk(top)]
    found = {n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name}
    for node in nodes:
        if isinstance(node, _Function):
            for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                said = ast.unparse(arg.annotation) if arg.annotation else ""
                if arg.arg in _EXCEPTION_PARAMETERS or "Exception" in said or "Error" in said:
                    found.add(arg.arg)
    while True:                               # an assignment carries it on, so read until it settles
        before = len(found)
        for node in nodes:
            if isinstance(node, _Binding):
                value = getattr(node, "iter", None) or getattr(node, "value", None)
                if value is not None and _reads(value, found):
                    targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
                    found |= set().union(*(_bound(t) for t in targets))
        if len(found) == before:
            return found


def _is_sink(node: ast.AST) -> bool:
    """A log call, a ``print`` or a ``warnings.warn``, or the building of an error to raise."""
    if not isinstance(node, ast.Call):
        return False
    name = _called(node)
    if name == "with_traceback":
        return False                          # the same exception, going on
    if isinstance(node.func, ast.Attribute) and name in _LEVELS and node.args:
        return True
    return name == "print" or name.endswith(("Error", "Exception"))


def _offences(source: str) -> "list[str]":
    """``line: text`` of every sink of ``source`` that carries an exception's text."""
    tree = ast.parse(source)
    functions = [n for n in ast.walk(tree) if isinstance(n, _Function)]
    outside = [n for n in tree.body if not isinstance(n, (*_Function, ast.ClassDef))]
    out: "dict[int, str]" = {}
    for scope in [*([f] for f in functions), outside]:
        names = _tainted(scope)
        nodes = [node for top in scope for node in ast.walk(top)]
        raised = {id(n.exc) for n in nodes if isinstance(n, ast.Raise)}
        for node in nodes:
            if not (_is_sink(node) or (id(node) in raised and isinstance(node, ast.Call)
                                       and _called(node) != "with_traceback")):
                continue
            assert isinstance(node, ast.Call)
            traced = _called(node) == "exception" or any(
                k.arg in ("exc_info", "stack_info")
                and not (isinstance(k.value, ast.Constant) and not k.value.value)
                for k in node.keywords)
            if traced or any(_reads(a, names) for a in [*node.args, *node.keywords]):
                out[node.lineno] = f"{node.lineno}: {' '.join(ast.unparse(node).split())}"
    return [out[line] for line in sorted(out)]


def _modules() -> "list[Path]":
    return sorted(PKG.rglob("*.py"))


def test_no_module_writes_an_exceptions_text():
    found = [f"{path.relative_to(PKG)}:{line}" for path in _modules()
             for line in _offences(path.read_text(encoding="utf-8"))]
    assert found == [], "name the exception's class (type(exc).__name__), never its text"


def test_the_reader_reads_the_package():
    """Control: a reader that found no module, or no log call, would pass over anything."""
    nodes = [n for path in _modules() for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))]
    assert sum(_is_sink(n) for n in nodes) >= 12
    assert sum(isinstance(n, ast.ExceptHandler) and bool(n.name) for n in nodes) >= 3


@pytest.mark.parametrize("line", [
    'log.warning("event=x error=%s", exc)',
    'log.warning("event=x error=%s", str(exc))',
    'log.warning("event=x error=%r", exc.args)',
    'log.warning(f"event=x error={exc}")',
    'log.warning("event=x error=" + repr(exc))',
    'log.warning("event=x", extra={"error": exc})',
    'log.warning("event=x", exc_info=True)',
    'log.exception("event=x")',
    'self._log.error("event=x body=%s", exc.response.text)',
    'text = str(exc)[:80]; log.info("event=x error=%s", text)',
    'log.info("event=x error=%s", traceback.format_exc())',
    'self.last = exc; log.info("event=x error=%s", self.last)',
    'print(exc)',
    'raise ValueError(f"refused: {exc}")',
    'raise Refused("refused", exc) from exc',
    'failure = ValueError(str(exc)); raise failure',
])
def test_the_reader_sees_a_planted_line(line):
    source = "try:\n    work()\nexcept Exception as exc:\n" + textwrap.indent(
        line.replace("; ", "\n"), "    ")
    assert len(_offences(source)) == 1, line
    inside = "def f(self):\n" + textwrap.indent(source, "    ")
    assert len(_offences(inside)) == 1, line


def test_the_reader_sees_an_exception_that_arrived_as_an_argument():
    assert _offences("def warn(log, failure: Exception):\n    log.info('event=x %s', failure)")
    assert _offences("def warn(log, exc):\n    log.info('event=x %s', exc)")


@pytest.mark.parametrize("line", [
    'log.warning("event=x error=%s", type(exc).__name__)',
    'log.warning("event=x left=%s", isinstance(exc, OSError))',
    'log.warning("event=x key=%s", key)',
    'raise Refused(type(exc).__name__) from exc',
    'raise exc.with_traceback(None)',
    'self.last = exc; raise Refused(f"after {self.tries} tries")',
    'raise',
])
def test_the_reader_leaves_a_clean_line_alone(line):
    """The other control: a reader that refused everything would prove nothing either."""
    body = textwrap.indent(line.replace("; ", "\n"), "    ")
    assert _offences(f"try:\n    work()\nexcept Exception as exc:\n{body}") == []


# ── the behaviour half ────────────────────────────────────────────────────────────────────────

MIDDLE = "w7Qz-tarn-velk-90"
#: What a parser's error can look like: the line it could not read.
FOREIGN = f"could not read: api_token: pre-{MIDDLE}-post"
PROMPT = "---\nname: x\n---\nthe body"


class _ScannerError(Exception):
    """The shape of a YAML error: its text quotes the file."""


async def _frontmatter(monkeypatch, tmp_path):
    def safe_load(text):
        raise _ScannerError(FOREIGN)

    # A stand-in for the optional [yaml] extra, so the case runs with it and without it.
    monkeypatch.setitem(sys.modules, "yaml", pytypes.SimpleNamespace(safe_load=safe_load))
    assert loader.parse_frontmatter(PROMPT) == ({}, PROMPT)


async def _frontmatter_unreadable(monkeypatch, tmp_path):
    pytest.importorskip("yaml", reason="the [yaml] extra")
    text = f"---\napi_token: [pre-{MIDDLE}-post\n---\nthe body"
    assert loader.parse_frontmatter(text) == ({}, text)


async def _meta(monkeypatch, tmp_path, *, failure=KeyError(FOREIGN)):
    def loads(text):
        raise failure

    monkeypatch.setattr(loader, "json", pytypes.SimpleNamespace(
        loads=loads, JSONDecodeError=json.JSONDecodeError))
    (tmp_path / "voice.txt").write_text("the body", encoding="utf-8")
    (tmp_path / "voice_meta.json").write_text("{}", encoding="utf-8")
    assert loader.load_prompt(tmp_path, "voice.txt", version="2") == "the body"


async def _meta_not_json(monkeypatch, tmp_path):
    """This error carries the whole document it was given, in ``doc``."""
    await _meta(monkeypatch, tmp_path, failure=json.JSONDecodeError(FOREIGN, FOREIGN, 0))


async def _template(monkeypatch, tmp_path):
    class Store:
        async def remember(self, *args, **kwargs):
            raise RuntimeError(FOREIGN)

    assert await TemplateRecorder(Store()).remember_all("t", {"persona": ("abc123", "the body")}) == 0


CASES = {
    "frontmatter": (_frontmatter, "event=frontmatter_parse_failed error=_ScannerError"),
    "frontmatter, the real parser": (_frontmatter_unreadable, "event=frontmatter_parse_failed error="),
    "meta": (_meta, "event=meta_parse_failed file=voice_meta.json error=KeyError"),
    "meta, not JSON": (_meta_not_json,
                       "event=meta_parse_failed file=voice_meta.json error=JSONDecodeError"),
    "template": (_template, "event=prompt_template_remember_failed"),
}


def _printable(record: logging.LogRecord) -> str:
    """Everything of a record a handler can write: rendered, raw, and with its traceback."""
    return "\n".join([logging.Formatter().format(record), record.getMessage(), repr(record.args),
                      repr(record.exc_info), repr(vars(record))])


@pytest.mark.parametrize("case", sorted(CASES))
async def test_the_line_names_the_class_and_never_the_text(case, monkeypatch, tmp_path, caplog):
    drive, says = CASES[case]
    with caplog.at_level(logging.DEBUG, logger="cogno_persona"):
        await drive(monkeypatch, tmp_path)
    assert [r for r in caplog.records if r.getMessage().startswith(says)], (
        f"the line this case is for did not run: {says}")
    assert [r.getMessage() for r in caplog.records if MIDDLE in _printable(r)] == []


def test_the_behaviour_check_sees_a_planted_text(caplog):
    """Control: in the message, and in an argument that renders clean."""
    class Quiet:
        def __str__(self):
            return "x"

        def __repr__(self):
            return FOREIGN

    with caplog.at_level(logging.INFO, logger="cogno_persona.planted"):
        logging.getLogger("cogno_persona.planted").info("%s", FOREIGN)
        logging.getLogger("cogno_persona.planted").info("%s", Quiet())
    assert [MIDDLE in _printable(r) for r in caplog.records] == [True, True]
