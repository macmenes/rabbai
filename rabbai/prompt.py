"""The input box.

A rounded, dim box that the question is typed into. Everything the old launch
screen said on lines of its own — the model, the streak, the slash-command
hints, the current mode — is set into the box's borders instead, the way a
fieldset carries its legend:

    ╭─ glm-5.2 · neuralwatt ────────────────────── 12 day streak ─╮
    │ › what does the Rambam mean by love of God                  │
    ╰─ /help · /study · /page N ────────────────────────── chat ──╯

Four lines of chrome become none, and every one of those facts stays on screen
while you type instead of scrolling away.

## Why this reads the line itself

The first version drew the box, walked the cursor back up into it, and let
`input()` do the reading, so that readline kept its history and its editing
keys. That works exactly until the line gets long. readline knows the terminal
width and nothing about the box, so at somewhere past sixty characters the text
runs straight through the right border, wraps at the true screen edge, and the
second row lands on top of the bottom border — the box comes apart while you
are still typing into it, and the longer the question the worse it looks.

There is no fixing that from outside readline: it will not tell you where the
cursor is and libedit (which is what Python links against on macOS) ignores the
pre-input and redisplay hooks that would let you take over the drawing.

So the box reads its own line. The terminal goes into raw mode, every keystroke
is handled here, and the whole box is redrawn from the buffer each time — which
means the text wraps *inside* the box, at the box's width, and the box simply
grows downwards to hold it. Nothing can overflow, because nothing is drawn by
anyone else.

What that costs is that the editing keys are ours to provide, so they are all
here: arrows, word motion, Home/End, the readline control keys, kill and yank,
history on Up/Down, and bracketed paste. What it buys, besides a box that never
breaks, is Hebrew that measures correctly (nikkud are combining marks and take
no width), a cursor that can walk back into the prefill, and multi-line input
on Alt-Enter.

When stdout is not a terminal — piped, or under a test — none of this applies
and the old `input()` path still runs.
"""

from __future__ import annotations

import os
import select
import shutil
import sys
import unicodedata
from pathlib import Path

from .art import visible_len

TOP_LEFT, TOP_RIGHT = "╭", "╮"
BOT_LEFT, BOT_RIGHT = "╰", "╯"
SIDE, DASH = "│", "─"

MARKER = "›"
#: Shown in the gutter of a row that has more text above or below it than the
#: box is currently tall enough to show.
MORE = "⋮"

#: Columns of chrome around the text: "│ › " on the left, " │" on the right.
#: The right-hand space is the padding the old box did not have — text used to
#: run up against the border.
GUTTER = 4
PAD = 2

#: The tallest the box may grow before it starts scrolling instead. A pasted
#: paragraph should not push the conversation off the screen.
MAX_ROWS = 8

HISTORY_PATH = Path.home() / ".rabbai_history"
HISTORY_LIMIT = 2000


# ---------------------------------------------------------------------------
# measurement and wrapping
# ---------------------------------------------------------------------------


def char_width(ch: str) -> int:
    """Columns one character occupies. Combining marks occupy none."""
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Cf"):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def wrap_indices(text: str, width: int) -> list[tuple[int, int]]:
    """Split `text` into (start, end) ranges that each fit `width` columns.

    Index ranges rather than strings, because the caret is an index and has to
    be locatable in the result. The ranges tile the whole string in order, so
    every position — including the one past the last character — belongs to
    exactly one row.

    Breaks happen at a space where there is one, and mid-word where there is
    not; "\\n" is a hard break and stays at the end of the row it ends.
    """
    if width < 1:
        width = 1
    if not text:
        return [(0, 0)]

    rows: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        newline = text.find("\n", i)
        stop = n if newline == -1 else newline
        if stop == i:  # an empty line
            rows.append((i, i + 1))
            i += 1
            continue
        j = i
        while j < stop:
            end = _advance(text, j, stop, width)
            if end < stop:
                space = text.rfind(" ", j + 1, end + 1)
                if space > j:
                    end = space + 1
            rows.append((j, end))
            j = end
        if newline != -1:
            start, end = rows[-1]
            rows[-1] = (start, end + 1)  # the newline belongs to the row it ends
            i = newline + 1
            if i == n:
                rows.append((n, n))  # a trailing newline opens an empty row
        else:
            i = stop
    return rows


def _advance(text: str, start: int, stop: int, width: int) -> int:
    """The largest index ≤ stop whose text from `start` still fits `width`."""
    col, i = 0, start
    while i < stop:
        step = char_width(text[i])
        if col + step > width:
            break
        col += step
        i += 1
    return max(i, start + 1)  # always make progress, even on a too-wide glyph


def locate(text: str, rows: list[tuple[int, int]], cursor: int) -> tuple[int, int]:
    """Which row the caret is on, and how many columns into it.

    Where a row boundary is ambiguous — the caret sits at the end of one row
    and the start of the next — the later row wins, which is what a terminal
    does when you type past the edge.
    """
    index = 0
    for k, (start, end) in enumerate(rows):
        if start <= cursor <= end:
            index = k
    start = rows[index][0]
    return index, sum(char_width(c) for c in text[start:cursor])


def layout(text: str, cursor: int, width: int, max_rows: int = MAX_ROWS):
    """Everything needed to draw the input area.

    Returns (rows, caret_row, caret_col, offset, more_above, more_below) where
    `rows` are the visible slices of text, `caret_row` indexes into them, and
    `offset` is how many rows were scrolled off the top.
    """
    spans = wrap_indices(text, width)
    caret_row, caret_col = locate(text, spans, cursor)

    # The caret sitting exactly at the right edge of the final row has nowhere
    # to be drawn; give it a row of its own rather than putting it on the border.
    if caret_col >= width and caret_row == len(spans) - 1:
        spans.append((len(text), len(text)))
        caret_row, caret_col = len(spans) - 1, 0

    offset = 0
    if len(spans) > max_rows:
        offset = min(max(0, caret_row - max_rows + 1), len(spans) - max_rows)
    visible = spans[offset:offset + max_rows]
    rows = [text[s:e].replace("\n", "") for s, e in visible]
    return (
        rows,
        caret_row - offset,
        caret_col,
        offset,
        offset > 0,
        offset + max_rows < len(spans),
    )


def raw_capable() -> bool:
    """Whether the terminal can be put into raw mode and drawn on directly.

    False under a pipe, a test, or an interpreter without termios — all of
    which fall back to `input()` and readline. The CLI asks this too, to know
    whether readline owns the history file this session or the editor does.
    """
    try:
        import termios  # noqa: F401
    except ImportError:  # pragma: no cover — not macOS or Linux
        return False
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


# ---------------------------------------------------------------------------
# history
# ---------------------------------------------------------------------------


class History:
    """Past questions, on disk, shared with the readline fallback.

    One entry per line, so the file stays the plain `.rabbai_history` that
    readline wrote before this existed. A multi-line question is stored with
    its newlines escaped rather than being allowed to become several entries.
    """

    def __init__(self, path: Path | None = HISTORY_PATH, limit: int = HISTORY_LIMIT):
        self.path = path
        self.limit = limit
        self.entries: list[str] = []
        self.index: int | None = None  # None = not browsing
        self.draft = ""
        self.load()

    def load(self) -> None:
        if not self.path:
            return
        try:
            raw = Path(self.path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        self.entries = [
            line.replace("\\n", "\n") for line in raw.splitlines() if line.strip()
        ]

    def save(self) -> None:
        if not self.path:
            return
        try:
            Path(self.path).write_text(
                "\n".join(e.replace("\n", "\\n") for e in self.entries[-self.limit:])
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    def add(self, line: str) -> None:
        """Record a submitted line. Blanks and immediate repeats are dropped."""
        line = line.strip()
        if not line:
            return
        if self.entries and self.entries[-1] == line:
            return
        self.entries.append(line)
        self.save()

    # -- browsing ----------------------------------------------------------

    def previous(self, current: str) -> str | None:
        if not self.entries:
            return None
        if self.index is None:
            self.draft = current
            self.index = len(self.entries)
        if self.index == 0:
            return None
        self.index -= 1
        return self.entries[self.index]

    def next(self) -> str | None:
        if self.index is None:
            return None
        self.index += 1
        if self.index >= len(self.entries):
            self.index = None
            return self.draft
        return self.entries[self.index]

    def reset(self) -> None:
        self.index = None
        self.draft = ""


# ---------------------------------------------------------------------------
# the box
# ---------------------------------------------------------------------------


class PromptBox:
    """Reads one line at a time from inside a drawn box."""

    def __init__(
        self,
        *,
        title: str = "",
        note: str = "",
        hint: str = "",
        badge: str = "",
        colour: bool = True,
        max_width: int = 96,
        history: History | None = None,
    ):
        self.title = title  # top border, left
        self.note = note    # top border, right
        self.hint = hint    # bottom border, left
        self.badge = badge  # bottom border, right
        self.colour = colour
        self.max_width = max_width
        self.history = history

    # -- geometry ----------------------------------------------------------

    def _term_size(self) -> os.terminal_size:
        return shutil.get_terminal_size((80, 24))

    def _term_width(self) -> int:
        return self._term_size().columns

    def _width(self) -> int:
        return max(24, min(self._term_width(), self.max_width))

    def _text_width(self) -> int:
        return max(8, self._width() - GUTTER - PAD)

    def _max_rows(self) -> int:
        """Never let the box grow taller than the screen it is drawn on."""
        return max(1, min(MAX_ROWS, self._term_size().lines - 4))

    # -- styling -----------------------------------------------------------

    def _dim(self, text: str) -> str:
        return f"\033[2m{text}\033[0m" if self.colour else text

    def _accent(self, text: str) -> str:
        return f"\033[38;5;31m{text}\033[0m" if self.colour else text

    def _prompt(self, prefill: str = "") -> str:
        """The readline prompt for the fallback path: border, marker, prefill.

        Escapes are fenced in \\001/\\002 so readline counts the prompt as four
        columns wide and not as the twenty-odd bytes it actually is; without
        the fences, editing a long line wraps in the wrong place.
        """
        if not self.colour:
            return f"{SIDE} {MARKER} {prefill}"
        return (
            f"\001\033[2m\002{SIDE}\001\033[0m\002 "
            f"\001\033[38;5;31m\002{MARKER}\001\033[0m\002 "
            f"{prefill}"
        )

    # -- the box -----------------------------------------------------------

    def _border(self, width: int, caps: tuple[str, str], left: str, right: str) -> str:
        """One border line with labels set into it.

        Labels are dropped whole rather than truncated when the terminal is
        narrow — half a slash command is worse than none — and the right one
        goes first, since the left one carries the hints.
        """
        inner = width - 2
        left_s = f"{DASH} {left} " if left else ""
        right_s = f" {right} {DASH}" if right else ""

        # Two labels need dashes visibly running between them, so they cost a
        # wider margin than one label alone does.
        if visible_len(left_s) + visible_len(right_s) + 4 > inner:
            right_s = ""
        if visible_len(left_s) + 2 > inner:
            left_s = ""

        fill = inner - visible_len(left_s) - visible_len(right_s)
        return self._dim(caps[0] + left_s + DASH * max(0, fill) + right_s + caps[1])

    def _top(self, width: int) -> str:
        return self._border(width, (TOP_LEFT, TOP_RIGHT), self.title, self.note)

    def _bottom(self, width: int) -> str:
        return self._border(width, (BOT_LEFT, BOT_RIGHT), self.hint, self.badge)

    def _row(self, text: str, gutter: str) -> str:
        """One text row of the box, borders and padding included.

        Padded out to the full inner width so that a row which used to be
        longer is covered rather than left showing through.
        """
        pad = max(0, self._text_width() - visible_len(text))
        return (
            self._dim(SIDE)
            + " "
            + (self._accent(gutter) if gutter == MARKER else self._dim(gutter))
            + " "
            + text
            + " " * pad
            + " "
            + self._dim(SIDE)
        )

    def render(self, text: str, cursor: int) -> tuple[list[str], int, int]:
        """The whole block as it should appear, and where the caret goes.

        The block opens with a blank line: the box needs air between itself
        and the answer above it, and drawing that line here rather than
        printing it means the erase takes it away again.
        """
        width = self._width()
        rows, caret_row, caret_col, _, above, below = layout(
            text, cursor, self._text_width(), self._max_rows()
        )

        lines = ["", self._top(width)]
        for i, row in enumerate(rows):
            if (i == 0 and above) or (i == len(rows) - 1 and below):
                gutter = MORE
            else:
                gutter = MARKER if i == 0 and not above else " "
            lines.append(self._row(row, gutter))
        lines.append(self._bottom(width))
        return lines, 2 + caret_row, GUTTER + caret_col

    # -- reading -----------------------------------------------------------

    def interactive(self) -> bool:
        """Whether this box will drive the terminal itself."""
        return raw_capable()

    def ask(self, prefill: str = "") -> str:
        """Draw the box and read one line. Raises EOFError / KeyboardInterrupt.

        `prefill` carries over the keystroke that ended the launch animation,
        so the character typed to stop the rabbi staring at the cursor still
        starts the sentence rather than being swallowed.
        """
        if not self.interactive():
            return self._ask_with_readline(prefill)
        editor = LineEditor(self, prefill=prefill, history=self.history)
        try:
            return editor.run()
        except _NoRawMode:
            return self._ask_with_readline(prefill)

    def _ask_with_readline(self, prefill: str = "") -> str:
        """The pre-raw-mode path, kept for pipes, dumb terminals and tests."""
        if not self.colour and not sys.stdout.isatty():
            return input(f"{MARKER} ")

        width = self._width()
        prompt = self._prompt(prefill)

        sys.stdout.write("\n")
        sys.stdout.write(self._top(width) + "\n")
        # The input row is drawn complete, right border and all, before the
        # cursor is walked back into it: the box has to look finished while it
        # is being typed into, not only afterwards.
        sys.stdout.write(SIDE + " " * (width - 2) + SIDE + "\n")
        sys.stdout.write(self._bottom(width) + "\n")
        sys.stdout.write("\033[2A\r")
        sys.stdout.flush()

        try:
            line = input(prompt)
        except (EOFError, KeyboardInterrupt):
            # Two things differ from the submitted case. The abandoned text is
            # still in readline's buffer and has to be measured, because a long
            # line had wrapped past the bottom border. And readline prints no
            # newline when it is interrupted, so the cursor is still *on* the
            # last text row rather than below it — one row less to climb.
            self._erase(up=self._rows_used(self._pending()) + 1)
            raise

        # Enter echoed a newline, so the cursor sits one row below the text.
        self._erase(up=self._rows_used(prefill + line) + 2)
        return prefill + line

    @staticmethod
    def _pending() -> str:
        """Whatever was typed but not submitted. Empty if readline is absent."""
        try:
            import readline
        except ImportError:
            return ""
        try:
            return readline.get_line_buffer()
        except (AttributeError, ValueError):
            return ""

    def _rows_used(self, line: str) -> int:
        """How many screen rows the typed line ended up occupying.

        One, unless it was long enough to wrap past the right edge of the
        terminal — in which case it has eaten the bottom border and the erase
        has to reach further up. Only the readline path can get into that
        state; the editor wraps inside the box instead.
        """
        cols = max(1, self._term_width())
        used = GUTTER + visible_len(line)
        return 1 + used // cols

    @staticmethod
    def erase_sequence(up: int) -> str:
        """Climb `up` rows to the box's top border and clear from there down."""
        climb = f"\033[{up}A" if up > 0 else ""
        return f"{climb}\r\033[J"

    def _erase(self, up: int) -> None:
        sys.stdout.write(self.erase_sequence(up))
        sys.stdout.flush()

    # -- the transcript line that replaces the box -------------------------

    def echo(self, line: str) -> str:
        """The submitted message, styled the way it will sit in scrollback."""
        first, *rest = line.split("\n")
        out = [f"  {self._accent(MARKER)} {first}"]
        out += [f"    {r}" for r in rest]
        return "\n".join(out)


# ---------------------------------------------------------------------------
# the editor
# ---------------------------------------------------------------------------


class _NoRawMode(Exception):
    """The terminal would not go into raw mode; fall back to readline."""


#: Word characters, for Ctrl-W / Alt-B / Alt-F. Anything that is not a space
#: counts, so "Deuteronomy 11:26" is two words and not five.
def _is_word(ch: str) -> bool:
    return not ch.isspace()


class LineEditor:
    """One line of input, read a keystroke at a time and drawn inside a box.

    The buffer and the cursor are the whole of the state; every key handler
    changes those two and asks for a redraw. `handle` is deliberately free of
    terminal access so the key map can be tested without a pty.
    """

    def __init__(self, box: PromptBox, prefill: str = "", history: History | None = None):
        self.box = box
        self.text = prefill
        self.cursor = len(prefill)
        self.history = history if history is not None else History()
        self.kill = ""      # what Ctrl-K / Ctrl-U / Ctrl-W took, for Ctrl-Y
        self.drawn: int | None = None  # caret line index of the last draw

    # -- editing -----------------------------------------------------------

    def insert(self, text: str) -> None:
        self.text = self.text[:self.cursor] + text + self.text[self.cursor:]
        self.cursor += len(text)

    def _word_left(self) -> int:
        i = self.cursor
        while i > 0 and not _is_word(self.text[i - 1]):
            i -= 1
        while i > 0 and _is_word(self.text[i - 1]):
            i -= 1
        return i

    def _word_right(self) -> int:
        i, n = self.cursor, len(self.text)
        while i < n and not _is_word(self.text[i]):
            i += 1
        while i < n and _is_word(self.text[i]):
            i += 1
        return i

    def _rows(self) -> list[tuple[int, int]]:
        return wrap_indices(self.text, self.box._text_width())

    def _row_move(self, delta: int) -> bool:
        """Move the caret a visual row up or down. False if there is no row."""
        rows = self._rows()
        row, col = locate(self.text, rows, self.cursor)
        target = row + delta
        if target < 0 or target >= len(rows):
            return False
        start, end = rows[target]
        # Walk the target row to the same column, stopping at its end.
        i, used = start, 0
        while i < end and used < col:
            step = char_width(self.text[i])
            if used + step > col:
                break
            used += step
            i += 1
        if i > start and self.text[i - 1:i] == "\n":
            i -= 1
        self.cursor = min(i, len(self.text))
        return True

    def _recall(self, entry: str | None) -> None:
        if entry is None:
            return
        self.text = entry
        self.cursor = len(entry)

    # -- the key map -------------------------------------------------------

    def handle(self, key: str) -> str | None:
        """Apply one key. Returns "submit", "cancel", "eof", or None."""
        if key.startswith("paste:"):
            # A pasted block keeps its line breaks; the shape of what was
            # pasted is usually load-bearing (a verse, a list of refs).
            self.insert(key[6:].replace("\r\n", "\n").replace("\r", "\n"))
            return None

        if len(key) == 1 and (key.isprintable() or key == "\t"):
            self.insert(key)
            return None

        handler = getattr(self, f"_key_{_KEY_NAMES.get(key, '')}", None)
        if handler is not None:
            return handler()
        return None

    # motion
    def _key_left(self):
        self.cursor = max(0, self.cursor - 1)

    def _key_right(self):
        self.cursor = min(len(self.text), self.cursor + 1)

    def _key_word_left(self):
        self.cursor = self._word_left()

    def _key_word_right(self):
        self.cursor = self._word_right()

    def _key_home(self):
        self.cursor = 0

    def _key_end(self):
        self.cursor = len(self.text)

    def _key_up(self):
        # Up moves within the text while there is text above; only from the
        # first row does it reach back into what was asked before.
        if not self._row_move(-1):
            self._recall(self.history.previous(self.text))

    def _key_down(self):
        if not self._row_move(1):
            self._recall(self.history.next())

    # deletion
    def _key_backspace(self):
        if self.cursor:
            self.text = self.text[:self.cursor - 1] + self.text[self.cursor:]
            self.cursor -= 1

    def _key_delete(self):
        self.text = self.text[:self.cursor] + self.text[self.cursor + 1:]

    def _key_kill_to_end(self):
        self.kill = self.text[self.cursor:]
        self.text = self.text[:self.cursor]

    def _key_kill_to_start(self):
        self.kill = self.text[:self.cursor]
        self.text = self.text[self.cursor:]
        self.cursor = 0

    def _key_kill_word(self):
        start = self._word_left()
        self.kill = self.text[start:self.cursor]
        self.text = self.text[:start] + self.text[self.cursor:]
        self.cursor = start

    def _key_yank(self):
        self.insert(self.kill)

    # the line itself
    def _key_submit(self):
        return "submit"

    def _key_newline(self):
        self.insert("\n")

    def _key_interrupt(self):
        return "cancel"

    def _key_eof(self):
        # Ctrl-D on an empty line leaves; on a line with text it is the
        # forward delete, which is what every other shell does with it.
        if not self.text:
            return "eof"
        self._key_delete()
        return None

    def _key_clear(self):
        # Ctrl-L: scrub the screen and start the box at the top of it.
        sys.stdout.write("\033[2J\033[H")
        self.drawn = None
        return None

    # -- drawing -----------------------------------------------------------

    def draw(self) -> None:
        lines, caret_line, caret_col = self.box.render(self.text, self.cursor)
        # Hidden while the box is rewritten: the cursor would otherwise be
        # seen skating along the bottom border on every keystroke.
        out = ["\033[?25l"]
        if self.drawn is not None:
            out.append(self.box.erase_sequence(self.drawn))
        out.append("\r\n".join(lines))
        climb = (len(lines) - 1) - caret_line
        if climb > 0:
            out.append(f"\033[{climb}A")
        out.append("\r")
        if caret_col > 0:
            out.append(f"\033[{caret_col}C")
        out.append("\033[?25h")
        sys.stdout.write("".join(out))
        sys.stdout.flush()
        self.drawn = caret_line

    def erase(self) -> None:
        if self.drawn is None:
            return
        sys.stdout.write(self.box.erase_sequence(self.drawn))
        sys.stdout.flush()
        self.drawn = None

    # -- the loop ----------------------------------------------------------

    def run(self) -> str:
        try:
            import termios
            import tty
        except ImportError as exc:  # pragma: no cover — not macOS or Linux
            raise _NoRawMode(str(exc)) from exc

        fd = sys.stdin.fileno()
        try:
            saved = termios.tcgetattr(fd)
        except termios.error as exc:
            raise _NoRawMode(str(exc)) from exc

        self.history.reset()
        width = self.box._width()
        try:
            tty.setraw(fd)
            sys.stdout.write("\033[?2004h")  # bracketed paste on
            self.draw()
            while True:
                key = read_key(fd)
                if key is None:
                    # Nothing arrived, but the window may have been resized —
                    # a box drawn to the old width is worse than a redraw.
                    if self.box._width() != width:
                        width = self.box._width()
                        self.draw()
                    continue
                action = self.handle(key)
                if action == "submit":
                    self.erase()
                    self.history.add(self.text)
                    return self.text
                if action == "cancel":
                    self.erase()
                    raise KeyboardInterrupt
                if action == "eof":
                    self.erase()
                    raise EOFError
                self.draw()
        finally:
            # Paste mode off, cursor back on however we left — an exception
            # mid-draw must not hand the terminal back without a cursor.
            sys.stdout.write("\033[?2004l\033[?25h")
            sys.stdout.flush()
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------

#: Escape-sequence and control-byte names, mapped to the handler suffix they
#: dispatch to. Everything printable is inserted and never reaches this table.
_KEY_NAMES = {
    "left": "left", "right": "right", "up": "up", "down": "down",
    "home": "home", "end": "end", "delete": "delete",
    "word-left": "word_left", "word-right": "word_right",
    "backspace": "backspace",
    "enter": "submit", "alt-enter": "newline",
    "ctrl-a": "home", "ctrl-e": "end", "ctrl-b": "left", "ctrl-f": "right",
    "ctrl-k": "kill_to_end", "ctrl-u": "kill_to_start", "ctrl-w": "kill_word",
    "ctrl-y": "yank", "ctrl-c": "interrupt", "ctrl-d": "eof",
    "ctrl-l": "clear", "ctrl-p": "up", "ctrl-n": "down",
    "alt-b": "word_left", "alt-f": "word_right",
}

#: CSI final bytes that name a key on their own.
_CSI = {
    "A": "up", "B": "down", "C": "right", "D": "left",
    "H": "home", "F": "end",
}

#: CSI sequences of the form ESC [ <n> ~.
_CSI_TILDE = {"1": "home", "2": "insert", "3": "delete", "4": "end",
              "5": "page-up", "6": "page-down", "7": "home", "8": "end"}


def _readable(fd: int, timeout: float) -> bool:
    try:
        return bool(select.select([fd], [], [], timeout)[0])
    except (OSError, ValueError):  # pragma: no cover — fd went away
        return False


def _read_char(fd: int) -> str:
    """One character, assembled from however many bytes UTF-8 needed."""
    first = os.read(fd, 1)
    if not first:
        raise EOFError
    byte = first[0]
    extra = 0
    if byte >= 0xF0:
        extra = 3
    elif byte >= 0xE0:
        extra = 2
    elif byte >= 0xC0:
        extra = 1
    buf = first
    while extra:
        buf += os.read(fd, 1)
        extra -= 1
    return buf.decode("utf-8", errors="replace")


def read_key(fd: int, timeout: float = 0.25) -> str | None:
    """The next keystroke as a name, or None if `timeout` passed with none.

    Names are the ones in `_KEY_NAMES`, a single printable character, or
    "paste:<text>" for a bracketed paste.
    """
    if not _readable(fd, timeout):
        return None
    ch = _read_char(fd)

    if ch == "\x1b":
        return _read_escape(fd)
    if ch == "\r":
        return "enter"
    if ch == "\n":
        return "alt-enter"
    if ch in ("\x7f", "\x08"):
        return "backspace"
    if len(ch) == 1 and ord(ch) < 0x20 and ch != "\t":
        return f"ctrl-{chr(ord(ch) + 96)}"
    return ch


def _read_escape(fd: int) -> str:
    """Whatever followed an ESC: a CSI sequence, an Alt-chord, or bare ESC."""
    if not _readable(fd, 0.05):
        return "escape"
    ch = _read_char(fd)

    if ch == "\r":
        return "alt-enter"
    if ch not in ("[", "O"):
        return f"alt-{ch.lower()}"

    if ch == "O":  # application cursor mode
        return _CSI.get(_read_char(fd), "escape")

    params = ""
    while True:
        if not _readable(fd, 0.05):
            return "escape"
        c = _read_char(fd)
        if "@" <= c <= "~":
            final = c
            break
        params += c

    if final == "~":
        if params == "200":
            return "paste:" + _read_paste(fd)
        if params == "201":
            return "escape"
        return _CSI_TILDE.get(params, "escape")

    if ";" in params:
        # ESC [ 1 ; 5 C — Ctrl/Alt with an arrow. Which modifier it was does
        # not matter here: both mean "by the word".
        name = _CSI.get(final, "escape")
        if name == "left":
            return "word-left"
        if name == "right":
            return "word-right"
        return name

    return _CSI.get(final, "escape")


def _read_paste(fd: int) -> str:
    """Everything up to the bracketed-paste terminator."""
    out = []
    terminator = "\x1b[201~"
    while True:
        try:
            out.append(_read_char(fd))
        except EOFError:
            break
        text = "".join(out)
        if text.endswith(terminator):
            return text[: -len(terminator)]
        if len(out) > 100_000:  # a runaway paste is still a paste
            return text
