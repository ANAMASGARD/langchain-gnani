"""Phrase buffering for a chat model's incremental text output."""

import re
from collections.abc import Iterator


class PhraseBuffer:
    """Emit complete speech phrases and flush the last fragment at end of input."""

    def __init__(self) -> None:
        self._text = ""

    def feed(self, fragment: str) -> Iterator[str]:
        self._text += fragment
        while self._text:
            boundary = re.search(r"[.!?।](?:\s+|$)", self._text)
            if boundary:
                end = boundary.end()
            elif len(self._text) > 180 and (space := self._text.rfind(" ", 0, 180)) > 0:
                end = space + 1
            else:
                break
            phrase, self._text = self._text[:end].strip(), self._text[end:]
            if phrase:
                yield phrase

    def finish(self) -> str:
        remaining, self._text = self._text.strip(), ""
        return remaining
