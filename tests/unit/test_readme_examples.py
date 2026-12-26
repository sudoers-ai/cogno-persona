"""The examples of `flows` and `contact` in the README run, and print what their comments say."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def _example(heading: str) -> str:
    page = README.read_text(encoding="utf-8")
    section = re.split(r"^##+ ", page.partition(f"\n### {heading}")[2], maxsplit=1, flags=re.M)[0]
    blocks = re.findall(r"^```python\n(.*?)^```", section, re.S | re.M)
    assert len(blocks) == 1, "the section has one example"
    return blocks[0]


@pytest.mark.parametrize("heading, lines", [("14. `flows`", 5), ("15. `contact`", 7)], ids=["flows", "contact"])
def test_the_example_prints_what_its_comments_say(heading, lines, capsys):
    source = _example(heading)
    said = [line.partition("  # ")[2].partition(" — ")[0].strip()
            for line in source.splitlines() if line.lstrip().startswith("print(")]
    exec(compile(source, str(README), "exec"), {"__name__": "readme_example"})
    assert len(said) == lines and capsys.readouterr().out.splitlines() == said
