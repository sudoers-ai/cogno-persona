"""The template behind a digest: content-addressed, tenant-scoped, and never why a turn dies."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timedelta, timezone

import pytest

from cogno_persona import prompt_templates
from cogno_persona.prompt_templates import (
    PROMPT_CUSTOM_OVERRIDE,
    PROMPT_LAYERS,
    PROMPT_PROVENANCE_REASONS,
    PROMPT_UNLABELLED,
    PROMPT_VERSIONED,
    REMEMBER_EVERY_S,
    InMemoryPromptTemplateStore,
    PromptTemplateStore,
    TemplateRecorder,
    as_utc,
    check_addressed,
    prompt_provenance,
)

T0 = datetime(2030, 1, 2, 12, 0, tzinfo=timezone.utc)


def sha(text: str) -> str:
    """A host's digest. Any function will do, as long as it is the one that labelled the turn."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@pytest.fixture
def store() -> InMemoryPromptTemplateStore:
    return InMemoryPromptTemplateStore(sha)


# ── the store ────────────────────────────────────────────────────────────────────────────

async def test_a_second_sighting_moves_only_last_seen_and_only_forward(store):
    text = "You are {secretary_name}. Speak to {identity_label}."
    await store.remember("acme", "ego", sha(text), text, now=T0)
    await store.remember("acme", "voice", sha(text), text, now=T0 + timedelta(hours=1))
    got = await store.get("acme", sha(text))
    assert (got.sha, got.layer, got.text, got.length) == (sha(text), "ego", text, len(text))
    assert (got.first_seen, got.last_seen) == (T0, T0 + timedelta(hours=1))
    await store.remember("acme", "ego", sha(text), text, now=T0 - timedelta(days=1))
    got = await store.get("acme", sha(text))
    assert (got.first_seen, got.last_seen) == (T0, T0 + timedelta(hours=1))
    assert len(await store.list("acme")) == 1


async def test_a_digest_is_not_a_key_without_its_tenant(store):
    await store.remember("acme", "ego", sha("a prompt"), "a prompt", now=T0)
    assert await store.get("acme", sha("a prompt")) is not None
    assert await store.get("globex", sha("a prompt")) is None
    assert await store.list("globex") == []
    assert await store.get("acme", "000000000000") is None


async def test_a_listing_is_newest_first_by_layer_clamped_and_without_the_text(store):
    for i, layer in enumerate(PROMPT_LAYERS):
        await store.remember("acme", layer, sha(layer), layer, now=T0 + timedelta(minutes=i))
    rows = await store.list("acme")
    assert [r.layer for r in rows] == ["voice", "judge", "scope", "ego"]
    assert all(not hasattr(r, "text") for r in rows)
    assert (rows[0].sha, rows[0].length, rows[0].first_seen) == (sha("voice"), 5, T0 + timedelta(minutes=3))
    assert [r.layer for r in await store.list("acme", layer="judge")] == ["judge"]
    assert len(await store.list("acme", limit=2)) == 2
    assert len(await store.list("acme", limit=0)) == 1


async def test_a_listing_defaults_to_a_hundred_rows(store):
    for i in range(101):
        await store.remember("acme", "ego", sha(str(i)), str(i), now=T0)
    rows = await store.list("acme")
    assert len(rows) == 100
    assert [r.sha for r in rows] == sorted((r.sha for r in rows), reverse=True)    # a stable order


async def test_a_text_that_is_not_the_one_behind_its_digest_is_refused(store):
    with pytest.raises(ValueError, match="content-addressed"):
        await store.remember("acme", "ego", sha("the template"), "the RENDERED text", now=T0)
    with pytest.raises(ValueError, match="unknown prompt layer"):
        await store.remember("acme", "system", sha("x"), "x", now=T0)
    for bad in (("", "x"), (sha("x"), "")):
        with pytest.raises(ValueError, match="both"):
            await store.remember("acme", "ego", *bad, now=T0)
    assert await store.list("acme") == []


def test_the_rule_is_the_adapters_too_and_the_digest_is_the_callers():
    check_addressed("ego", "OK", "ok", digest=str.upper)
    with pytest.raises(ValueError, match="content-addressed"):
        check_addressed("ego", sha("ok"), "ok", digest=str.upper)


def test_the_port_is_structural(store):
    assert isinstance(store, PromptTemplateStore)
    assert PROMPT_LAYERS == ("ego", "scope", "judge", "voice")


def test_an_instant_is_aware_and_a_naive_one_is_read_as_utc():
    assert as_utc(datetime(2030, 1, 2, 12, 0)) == T0
    other = datetime(2030, 1, 2, 9, 0, tzinfo=timezone(timedelta(hours=-3)))
    assert as_utc(other) is other
    before = datetime.now(timezone.utc)
    assert before <= as_utc(None) <= datetime.now(timezone.utc)


# ── the recorder ─────────────────────────────────────────────────────────────────────────

class Clock:
    t = 0.0

    def __call__(self) -> float:
        return self.t


TEMPLATES = {layer: (sha(f"t-{layer}"), f"t-{layer}") for layer in PROMPT_LAYERS}


async def test_every_layer_is_written_once_per_window(store):
    clock = Clock()
    rec = TemplateRecorder(store, now=clock)
    assert await rec.remember_all("acme", TEMPLATES, now=T0) == 4
    clock.t = REMEMBER_EVERY_S - 0.1
    assert await rec.remember_all("acme", TEMPLATES, now=T0 + timedelta(minutes=1)) == 0
    assert (await store.get("acme", sha("t-ego"))).last_seen == T0
    assert await rec.remember_all("globex", TEMPLATES, now=T0) == 4       # another tenant, another key
    clock.t = REMEMBER_EVERY_S
    assert await rec.remember_all("acme", TEMPLATES, now=T0 + timedelta(minutes=6)) == 4
    assert (await store.get("acme", sha("t-ego"))).last_seen == T0 + timedelta(minutes=6)


async def test_no_window_means_every_turn_writes(store):
    rec = TemplateRecorder(store, every_s=0, now=Clock())
    assert await rec.remember_all("acme", TEMPLATES, now=T0) == 4
    assert await rec.remember_all("acme", TEMPLATES, now=T0) == 4


async def test_an_empty_layer_or_an_empty_tenant_writes_nothing(store, caplog):
    rec = TemplateRecorder(store, now=Clock())
    assert await rec.remember_all("", TEMPLATES) == 0
    assert await rec.remember_all("acme", {"scope": ("", "x"), "judge": (sha("x"), ""),
                                           "ego": TEMPLATES["ego"]}) == 1
    assert [r.layer for r in await store.list("acme")] == ["ego"]
    assert caplog.records == []                                           # skipped, never a failure


async def test_the_throttle_forgets_the_oldest_key_and_never_grows_past_its_bound(store):
    rec = TemplateRecorder(store, now=Clock(), max_keys=2)
    one, two, three = ({"ego": (sha(t), t)} for t in ("one", "two", "three"))
    for turn in (one, two, three):
        assert await rec.remember_all("acme", turn, now=T0) == 1
    assert await rec.remember_all("acme", two, now=T0) == 0               # still remembered
    assert await rec.remember_all("acme", three, now=T0) == 0
    assert await rec.remember_all("acme", one, now=T0) == 1               # forgotten, written again
    tiny = TemplateRecorder(store, now=Clock(), max_keys=0)               # clamped to ONE key
    assert [await tiny.remember_all("acme", t, now=T0) for t in (one, one, two, one)] == [1, 0, 1, 1]


async def test_a_failing_store_costs_a_log_line_never_the_turn_and_is_retried(caplog):
    class Down:
        calls = 0

        async def remember(self, tenant_id, layer, sha, text, *, now=None):
            self.calls += 1
            raise RuntimeError(f"failing row contains ({text})")

    down = Down()
    rec = TemplateRecorder(down, now=Clock())
    secret = "the tenant's own direction"
    with caplog.at_level(logging.DEBUG, logger="cogno_persona"):
        for _ in range(2):
            assert await rec.remember_all("acme", {"ego": (sha(secret), secret)}) == 0
    assert down.calls == 2                                                # the sighting was forgotten
    assert [r.getMessage() for r in caplog.records] == [
        f"event=prompt_template_remember_failed tenant=acme layer=ego sha={sha(secret)} "
        "error=RuntimeError"] * 2
    assert secret not in caplog.text                                      # not in a traceback either


# ── why a turn carries no label ──────────────────────────────────────────────────────────

def test_an_override_wins_over_having_digests():
    labels = {"ego": "abc123"}
    assert prompt_provenance(labels, "You are somebody else.") == PROMPT_CUSTOM_OVERRIDE
    assert prompt_provenance(labels, None) == PROMPT_VERSIONED
    assert prompt_provenance(labels, "") == PROMPT_VERSIONED              # "" overrides nothing
    assert prompt_provenance({}, None) == prompt_provenance(None, "") == PROMPT_UNLABELLED


def test_the_vocabulary_is_closed_in_both_directions():
    answers = {prompt_provenance(shas, system) for shas in ({"ego": "a"}, {}, None)
               for system in ("x", "", None)}
    assert answers == set(PROMPT_PROVENANCE_REASONS)
    declared = {v for k, v in vars(prompt_templates).items()
                if k.startswith("PROMPT_") and isinstance(v, str) and k != "PROMPT_PROVENANCE"}
    assert declared == set(PROMPT_PROVENANCE_REASONS)
    assert (PROMPT_VERSIONED, PROMPT_CUSTOM_OVERRIDE, PROMPT_UNLABELLED) == (
        "versioned", "custom_override", "unlabelled")
    assert prompt_templates.PROMPT_PROVENANCE == "prompt_provenance"
