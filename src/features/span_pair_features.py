"""Features describing how the two marked spans of a Sub-Task 3 example relate to each other."""

from __future__ import annotations

import re

MARKER = re.compile(r"<(/?)(e[01])>")


def parse_spans(text: str) -> tuple[str, tuple[int, int], tuple[int, int]]:
    """Return the text without markers and the character offsets of E0 and E1."""
    pieces, starts, ends, length, last = [], {}, {}, 0, 0
    for match in MARKER.finditer(text):
        pieces.append(text[last : match.start()])
        length += len(pieces[-1])
        last = match.end()
        is_closing, name = match.groups()
        if is_closing:
            ends[name] = length
        else:
            starts[name] = length
    pieces.append(text[last:])
    clean = "".join(pieces)
    # some closing tags are missing in the corpus: those spans run to the end of the text
    e0 = (starts["e0"], ends.get("e0", len(clean)))
    e1 = (starts["e1"], ends.get("e1", len(clean)))
    return clean, e0, e1
