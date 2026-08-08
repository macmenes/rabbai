"""What a reasoning model's thinking looks like on screen.

GLM-5.2 and Kimi K3 stream their deliberation on a separate channel before the
answer begins. Printing it verbatim — which is what this did first — costs a
screen and a half of dim italics per question, and none of it is worth keeping:
by the time the answer arrives the thinking has scrolled the previous exchange
out of view, and scrollback stops reading as a transcript.

So the thinking is drawn on exactly one line, rewritten in place, and collapsed
when the answer starts:

    ⠹ 6s · so the Rambam's position here is about intellectual apprehension…
    ────────────────────────────────────────────────────────────── while thinking
    ✦ thought for 9s · the two readings differ on whether love precedes
      knowledge or follows it — give both, and name what is at stake.
    ───────────────────────────────────────────────────────────── once it answers

Nothing is lost: the full reasoning is still persisted with the turn, and
RABBAI_THINKING=full puts it back on screen.

The live line is the *last* thought rather than the first, because the first is
always the model restating the question and the last is where it has got to.
"""

from __future__ import annotations

import re
import sys
import time
import unicodedata
from typing import Callable, TextIO

from .art import visible_len, wrap
from .bidi import for_terminal

#: Braille spinner, one frame per eighth of a second.
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

#: Sentence-ish boundaries. Reasoning is not prose — it is half markdown, half
#: notes to self — so a bullet, a heading and a newline all end a thought as
#: surely as a full stop does.
_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\n+|(?:^|\s)[-*•]\s+")

#: Markdown scaffolding that carries no meaning once the text is one dim line.
_NOISE = re.compile(r"[*_`#]+")

#: A fragment shorter than this is a stub — "So:", "Step 3." — and reads as
#: nothing on its own, so it is shown joined to the thought before it.
_STUB = 24


def _clean(text: str) -> str:
    text = _NOISE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    # A bullet that opened a line is not caught by the boundary pattern, which
    # has already consumed the newline in front of it.
    return re.sub(r"^[-–•]\s*", "", text)


def fragments(text: str) -> list[str]:
    """The thinking, split into the units it is drawn in."""
    return [f for f in (_clean(p) for p in _BOUNDARY.split(text or "")) if f]


def gist(text: str, limit: int) -> str:
    """The thought it is on right now, in one line of at most `limit` columns.

    Stubs are joined backwards so the line never says only "So:".
    """
    parts = fragments(text)
    if not parts:
        return ""
    current = parts[-1]
    if len(parts) > 1 and visible_len(current) < _STUB:
        current = f"{parts[-2]} {current}"
    return truncate(current, limit)


def resume(text: str, limit: int, rows: int = 2) -> list[str]:
    """A two-line résumé of where the thinking ended up.

    Taken from the end, not the start: a model's last sentences are its
    conclusion, and the conclusion is the only part worth carrying into the
    scrollback next to the answer it produced.
    """
    parts = fragments(text)
    if not parts or limit <= 0:
        return []

    # Grow backwards from the last fragment for as long as the whole thing
    # still fits the rows available, so a short conclusion gets its lead-up.
    chosen = parts[-1:]
    for part in reversed(parts[:-1]):
        candidate = [part] + chosen
        if visible_len(" ".join(candidate)) > limit * rows:
            break
        chosen = candidate

    lines = wrap(" ".join(chosen), limit)[:rows]
    if not lines:
        return []
    # The tail may still overrun when a single fragment is longer than the
    # rows allow; the last line then ends in an ellipsis rather than a cut word.
    if visible_len(" ".join(lines)) < visible_len(" ".join(chosen)):
        lines[-1] = truncate(lines[-1] + " …", limit)
    return lines


def truncate(text: str, limit: int) -> str:
    """Cut to `limit` screen columns, ending in an ellipsis if anything went.

    Measured in columns, not codepoints: a line of vocalized Hebrew is mostly
    combining marks and would otherwise be cut to half its allowance.
    """
    if limit <= 0:
        return ""
    if visible_len(text) <= limit:
        return text
    out, used = [], 0
    for ch in text:
        cost = 0 if unicodedata.combining(ch) else visible_len(ch)
        if used + cost > limit - 1:
            break
        out.append(ch)
        used += cost
    return "".join(out).rstrip() + "…"


class Thinking:
    """The live line, and the résumé it collapses into.

    One instance per turn. `feed` takes reasoning deltas as they stream,
    `close` is called the moment the first answer token arrives — or the turn
    ends without one — and `abandon` wipes the line without a résumé, which is
    what Ctrl-C and errors want.
    """

    def __init__(
        self,
        mode: str = "line",
        *,
        colour: bool = True,
        width: Callable[[], int] | int = 80,
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.mode = mode if mode in {"line", "off", "full"} else "line"
        self.colour = colour
        self._width = width if callable(width) else (lambda: width)
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock
        self.text = ""
        self.started: float | None = None
        self.drawn = False
        self.closed = False

    # -- styling -----------------------------------------------------------

    def _dim(self, text: str) -> str:
        return f"\033[2m{text}\033[0m" if self.colour else text

    def _italic(self, text: str) -> str:
        return f"\033[2m\033[3m{text}\033[0m" if self.colour else text

    def _write(self, text: str) -> None:
        self.stream.write(text)
        self.stream.flush()

    # -- state -------------------------------------------------------------

    @property
    def elapsed(self) -> float:
        return 0.0 if self.started is None else self.clock() - self.started

    @property
    def active(self) -> bool:
        return self.started is not None and not self.closed

    def _spinner(self) -> str:
        return SPINNER[int(self.elapsed * 8) % len(SPINNER)]

    # -- streaming ---------------------------------------------------------

    def feed(self, text: str) -> None:
        """Take a reasoning delta and redraw."""
        if self.closed or not text:
            return
        if self.started is None:
            self.started = self.clock()
        self.text += text

        if self.mode == "full":
            if not self.drawn:
                self._write("\r\033[K  " + ("\033[2m\033[3m" if self.colour else ""))
                self.drawn = True
            self._write(text)
            return

        self._write("\r\033[K" + self._line())
        self.drawn = True

    def _line(self) -> str:
        """The live line: spinner, seconds, and where the thought has got to."""
        head = f"{self._spinner()} {self.elapsed:.0f}s"
        if self.mode == "off":
            return "  " + self._dim(f"{head} · thinking")
        room = max(0, self._width() - visible_len(head) - 6)
        current = gist(self.text, room)
        body = f"{head} · {for_terminal(current)}" if current else head
        return "  " + self._italic(body)

    # -- ending ------------------------------------------------------------

    def close(self, summarise: bool = True) -> list[str]:
        """Erase the live line and leave the résumé behind. Returns its lines.

        `summarise=False` keeps only the duration. That is what a round which
        ended in a tool call wants: the "⟢ searched: …" line printed directly
        underneath already says what the thinking decided to do, and repeating
        it as prose is noise.
        """
        if self.closed or self.started is None:
            self.closed = True
            return []
        self.closed = True

        if self.mode == "full":
            self._write(("\033[0m" if self.colour else "") + "\n\n")
            return []

        lines = self.summary(summarise)
        # A résumé is followed by the answer and wants air between the two; a
        # bare duration is followed by the tool line it belongs to, and wants
        # to sit directly on top of it.
        tail = "" if not lines else ("\n\n" if summarise else "\n")
        self._write("\r\033[K" + "\n".join(lines) + tail)
        return lines

    def abandon(self) -> None:
        """Wipe the line and say nothing — the turn failed or was interrupted."""
        if self.closed:
            return
        self.closed = True
        if self.drawn:
            self._write("\r\033[K" if self.mode != "full" else
                        (("\033[0m" if self.colour else "") + "\n"))

    def summary(self, summarise: bool = True) -> list[str]:
        """The one or two lines that stay in the scrollback."""
        if self.started is None:
            return []
        if self.mode == "off" or not summarise or not self.text.strip():
            return ["  " + self._dim(f"✦ thought for {self.elapsed:.0f}s")]
        head = f"✦ thought for {self.elapsed:.0f}s · "
        room = max(20, self._width() - visible_len(head) - 4)
        body = resume(self.text, room)
        if not body:
            return ["  " + self._dim(head.rstrip(" ·"))]
        first = self._dim(head + for_terminal(body[0]))
        lines = ["  " + first]
        for extra in body[1:]:
            lines.append("    " + self._dim(for_terminal(extra)))
        return lines
