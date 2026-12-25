"""How a host reads text — the two functions the routing and the scope lexicon take as parameters.

Doubles with the contract of the real thing and nothing more. Not a test module: pytest puts this
directory on ``sys.path``, so a test imports it by name.
"""

from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    """Lower-case, no combining marks, an ASCII apostrophe; blanks untouched."""
    plain = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return plain.casefold().replace("\u2019", "'")


def search_unnegated(patterns: "tuple[str, ...]", folded: str) -> bool:
    """Does any pattern match outside a negation? A match whose own clause has a negator before it
    does not count."""
    for m in re.finditer("|".join(patterns), folded):
        clause = re.split(r"[,.!?;:\n]", folded[:m.start()])[-1]
        if not re.search(r"\b(nao|not|don't|no)\b", clause):
            return True
    return False
