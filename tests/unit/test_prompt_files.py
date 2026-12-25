"""The prompt-file store: one behaviour, two adapters, and the categories are the caller's."""

from __future__ import annotations

import pytest

from cogno_persona.prompt_files import FilePromptStore, InMemoryPromptStore, PromptStore

CATEGORIES = ("alpha", "beta")


@pytest.fixture(params=["memory", "file"])
def store(request, tmp_path):
    if request.param == "memory":
        return InMemoryPromptStore(categories=CATEGORIES)
    return FilePromptStore(tmp_path, CATEGORIES)


def test_both_adapters_satisfy_the_port(store):
    assert isinstance(store, PromptStore)


async def test_the_declared_categories_are_listed_even_when_empty(store):
    assert await store.list_prompts() == {"alpha": [], "beta": []}


async def test_put_get_list_and_delete_round_trip(store):
    await store.put("alpha", "b.txt", "second")
    await store.put("alpha", "a.txt", "first — ação")
    assert await store.get("alpha", "a.txt") == "first — ação"
    assert await store.list_prompts() == {
        "alpha": [{"filename": "a.txt", "content": "first — ação"},      # sorted by filename
                  {"filename": "b.txt", "content": "second"}],
        "beta": []}
    await store.put("alpha", "a.txt", "edited")
    assert await store.get("alpha", "a.txt") == "edited"
    await store.delete("alpha", "a.txt")
    assert await store.get("alpha", "a.txt") is None


async def test_deleting_what_is_not_there_is_not_an_error(store):
    await store.delete("alpha", "ghost.txt")
    await store.delete("ghost", "ghost.txt")
    assert await store.get("ghost", "ghost.txt") is None


async def test_the_memory_store_takes_a_seed_and_keeps_a_category_nobody_declared():
    store = InMemoryPromptStore({"alpha": {"a.txt": "x"}, "extra": {"e.txt": "y"}},
                                categories=CATEGORIES)
    listed = await store.list_prompts()
    assert list(listed) == ["alpha", "beta", "extra"]
    assert listed["extra"] == [{"filename": "e.txt", "content": "y"}]
    assert await InMemoryPromptStore().list_prompts() == {}


async def test_the_seed_is_copied_and_not_shared():
    seed = {"alpha": {"a.txt": "x"}}
    await InMemoryPromptStore(seed).put("alpha", "a.txt", "changed")
    assert seed == {"alpha": {"a.txt": "x"}}


async def test_a_first_save_creates_the_root_and_the_category(tmp_path):
    store = FilePromptStore(tmp_path / "not" / "there", CATEGORIES)
    assert await store.list_prompts() == {"alpha": [], "beta": []}
    await store.put("alpha", "a.txt", "x")
    assert await store.get("alpha", "a.txt") == "x"


async def test_the_file_store_lists_only_its_categories_and_only_txt(tmp_path):
    store = FilePromptStore(tmp_path, ("alpha",))
    await store.put("alpha", "a.txt", "x")
    await store.put("alpha", "notes.md", "not listed")
    await store.put("other", "o.txt", "a category this store was not told about")
    assert await store.list_prompts() == {"alpha": [{"filename": "a.txt", "content": "x"}]}
    assert await store.get("other", "o.txt")                  # readable by name, never listed
    assert (tmp_path / "alpha" / "a.txt").read_text(encoding="utf-8") == "x"


@pytest.mark.parametrize("category,filename", [
    ("alpha", "../../outside.txt"),
    ("..", "outside.txt"),
    ("alpha", "/etc/hostname"),
    ("alpha", ".."),                                          # the root itself is not a file in it
])
async def test_a_path_that_leaves_the_root_is_refused_by_every_operation(tmp_path, category, filename):
    root = tmp_path / "prompts"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")
    store = FilePromptStore(root, CATEGORIES)
    for call in (store.get(category, filename), store.put(category, filename, "overwritten"),
                 store.delete(category, filename)):
        with pytest.raises(ValueError, match="escapes"):
            await call
    assert outside.read_text(encoding="utf-8") == "untouched"
