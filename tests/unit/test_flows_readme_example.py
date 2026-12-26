"""The example of `flows` in the README runs, and prints what its comments say."""

from __future__ import annotations

import re
from pathlib import Path

README = Path(__file__).resolve().parents[2] / "README.md"


def _example() -> str:
    page = README.read_text(encoding="utf-8")
    section = page.partition("\n### 14. `flows`")[2].partition("\n## ")[0]
    blocks = re.findall(r"^```python\n(.*?)^```", section, re.S | re.M)
    assert len(blocks) == 1, "the section of `flows` has one example"
    return blocks[0]


def test_the_example_prints_what_its_comments_say(capsys):
    source = _example()
    said = [line.partition("  # ")[2].partition(" — ")[0].strip()
            for line in source.splitlines() if line.lstrip().startswith("print(")]
    exec(compile(source, str(README), "exec"), {"__name__": "readme_example"})
    assert len(said) == 5 and capsys.readouterr().out.splitlines() == said
