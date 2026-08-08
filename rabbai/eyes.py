"""The rabbi watches the mouse.

While the launch screen is up and nothing has been typed yet, the two eye
cells of the portrait track the pointer. The first keypress ends it and the
prompt takes over.

Two things make this cheap enough to be worth doing.

A cell cannot hold a pupil *position* — it holds one glyph. But the quadrant
block characters give nine directions inside a single cell, so the portrait
grid in `art.py` does not change at all:

    ▘ ▀ ▝        NW  N  NE
    ▌ █ ▐         W  C   E
    ▖ ▄ ▗        SW  S  SE

And tracking stops before `input()` is ever called. Mouse reports arrive on
stdin as escape sequences, so leaving tracking on during the prompt would type
`[<35;42;9M` into the question being written. Ending first means readline
keeps its history and editing keys, which a raw-mode line editor would cost.

Whatever was typed to end the watch is handed back rather than swallowed, so
the character that interrupted the animation still starts the sentence.
"""

from __future__ import annotations

import atexit
import os
import re
import select
import sys
import termios
import time
import tty

from . import art

# ---------------------------------------------------------------------------
# terminal control
# ---------------------------------------------------------------------------

#: 1003 reports motion with no button held — without it the eyes only move
#: while dragging. 1006 switches coordinates to SGR, which is unbounded;
#: the default encoding caps out at column 223.
TRACK_ON = "\033[?1003h\033[?1006h"
TRACK_OFF = "\033[?1003l\033[?1006l"

HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"

#: ESC [ < button ; col ; row (M|m) — 1-based coordinates.
_MOUSE_RE = re.compile(rb"\033\[<(\d+);(\d+);(\d+)([Mm])")

#: Terminals known to implement any-event tracking. Others get a static
#: portrait rather than a screenful of mojibake.
_SUPPORTED = {"ghostty", "iterm.app", "kitty", "wezterm", "alacritty", "vscode"}

PUPILS = {
    (-1, -1): "▘", (0, -1): "▀", (1, -1): "▝",
    (-1, 0): "▌",  (0, 0): "█",  (1, 0): "▐",
    (-1, 1): "▖",  (0, 1): "▄",  (1, 1): "▗",
}

PUPIL_INK = 234
SCLERA_INK = 253

#: Within this many cells of an eye the pupil centres, so hovering over the
#: face is met with a straight look rather than a twitch.
CENTRE_RADIUS = 3


def enabled(stream=None) -> bool:
    """Whether to try this at all.

    `RABBAI_EYES=0` forces it off — the escape hatch for a terminal that
    claims support and mishandles it.
    """
    override = os.environ.get("RABBAI_EYES", "").strip().lower()
    if override in {"0", "false", "no", "off"}:
        return False
    if os.environ.get("NO_COLOR"):
        return False

    stream = stream or sys.stdout
    try:
        if not stream.isatty() or not sys.stdin.isatty():
            return False
    except (AttributeError, ValueError):
        return False

    if override in {"1", "true", "yes", "on"}:
        return True
    return (os.environ.get("TERM_PROGRAM") or "").lower() in _SUPPORTED


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def eye_cells(width: int) -> list[tuple[int, int]]:
    """Where the two eyes sit in the portrait, as (grid row, screen column).

    Read out of the grid rather than hardcoded, so moving an eye in
    `_PORTRAIT` moves it here too.
    """
    span = max(len(row.rstrip()) for row in art._PORTRAIT)
    pad = max(0, (width - span) // 2)
    out = []
    for r, row in enumerate(art._PORTRAIT):
        for c, cell in enumerate(row):
            if cell == ".":
                out.append((r, pad + c))
    # The mouth is drawn with the same ink; the eyes are the topmost pair.
    top = min((r for r, _ in out), default=0)
    return [(r, c) for r, c in out if r == top]


def rows_below_eyes() -> int:
    """How many lines the banner prints after the row the eyes are on."""
    lines = art.banner(width=80, colour=False).split("\n")
    # banner() starts with a blank line, then the portrait rows in order.
    eye_row = min(r for r, _ in eye_cells(80))
    return len(lines) - (1 + eye_row) - 1


def direction(eye_col: int, eye_row: int, mouse_col: int, mouse_row: int) -> tuple[int, int]:
    """Which way an eye at (col,row) should look to face the pointer.

    Rows are weighted double: a terminal cell is about twice as tall as it is
    wide, so a pointer three rows up is much further away than one three
    columns across, and treating them alike makes the gaze feel wrong.
    """
    dx = mouse_col - eye_col
    dy = (mouse_row - eye_row) * 2

    # Close in, look straight ahead. Without this the only centred position is
    # the single cell the eye occupies, so the pupil is forever pointing
    # somewhere instead of meeting you when you hover over the face.
    if abs(dx) <= CENTRE_RADIUS and abs(dy) <= CENTRE_RADIUS:
        return 0, 0

    # Further out, a deadzone proportional to the dominant axis keeps the
    # pupil from jittering between two glyphs when the pointer is nearly
    # aligned with the eye.
    span = max(abs(dx), abs(dy), 1)
    step = lambda v: 0 if abs(v) * 3 < span else (1 if v > 0 else -1)
    return step(dx), step(dy)


def pupil(dx: int, dy: int, colour: bool = True) -> str:
    """The glyph for one gaze direction, inked as pupil-on-sclera."""
    glyph = PUPILS.get((dx, dy), "█")
    if not colour:
        return glyph
    return f"\033[38;5;{PUPIL_INK};48;5;{SCLERA_INK}m{glyph}\033[0m"


def paint(cells: list[tuple[int, int]], up: int, dx: int, dy: int) -> str:
    """The escape sequence that redraws both eyes without moving the cursor."""
    out = ["\033[s"]  # save cursor
    eye_row = min(r for r, _ in cells)
    for row, col in cells:
        out.append(f"\033[{up - (row - eye_row)}A\r")
        if col:
            out.append(f"\033[{col}C")
        out.append(pupil(dx, dy))
        out.append("\033[u")  # back to where we were, ready for the next eye
        out.append("\033[s")
    out.append("\033[u")
    return "".join(out)


# ---------------------------------------------------------------------------
# the watch
# ---------------------------------------------------------------------------

def cursor_row(stream=None) -> int | None:
    """The terminal row the cursor is on, or None if it will not say.

    Wraps the query in its own brief raw-mode session so callers can ask
    without owning the terminal.
    """
    stream = stream or sys.stdout
    if not enabled(stream):
        return None
    fd = sys.stdin.fileno()
    try:
        saved = termios.tcgetattr(fd)
    except termios.error:
        return None
    try:
        tty.setcbreak(fd)
        return _cursor_row(fd, stream)
    except (OSError, ValueError):
        return None
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except termios.error:
            pass


def anchor(stream=None) -> int | None:
    """The absolute screen row of the eyes, asked right after the banner.

    Called before the rest of the launch screen prints, because afterwards the
    cursor has moved an unknown number of rows — `welcome()` writes a variable
    number of lines depending on the parsha, the quote and the terminal width.
    """
    row = cursor_row(stream)
    if row is None:
        return None
    return max(1, row - rows_below_eyes() - 1)


def watch(width: int, *, eye_row: int | None = None, timeout: float = 20.0,
          stream=None) -> str:
    """Track the pointer until a key is pressed. Returns what was typed.

    The returned string is whatever ended the watch — it belongs to the prompt
    that comes next, not to us.
    """
    stream = stream or sys.stdout
    if not enabled(stream):
        return ""

    cells = eye_cells(width)
    if len(cells) < 1 or eye_row is None:
        return ""

    fd = sys.stdin.fileno()
    try:
        saved = termios.tcgetattr(fd)
    except termios.error:
        return ""

    # A crash must not leave the terminal reporting every mouse move into the
    # user's shell, so the restore is registered before tracking is turned on.
    def restore() -> None:
        try:
            stream.write(TRACK_OFF + SHOW_CURSOR)
            stream.flush()
        except (ValueError, OSError):
            pass
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except termios.error:
            pass

    atexit.register(restore)

    typed = b""
    try:
        tty.setcbreak(fd)

        # How far the cursor has travelled since the eyes were drawn. Asked
        # before tracking starts: afterwards the reply would arrive shuffled
        # in with motion reports on the same stdin.
        here = _cursor_row(fd, stream)
        if here is None:
            return ""
        up = here - eye_row
        if up < 1:
            return ""  # the banner has scrolled off; nothing to animate
        eye_screen_row = eye_row

        stream.write(TRACK_ON + HIDE_CURSOR)
        stream.flush()

        deadline = time.monotonic() + timeout
        last = None
        buffer = b""

        while time.monotonic() < deadline:
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            chunk = os.read(fd, 1024)
            if not chunk:
                break
            buffer += chunk

            reports = list(_MOUSE_RE.finditer(buffer))
            if reports:
                col, row = int(reports[-1].group(2)), int(reports[-1].group(3))
                gaze = direction(cells[0][1], eye_screen_row, col, row)
                if gaze != last:
                    stream.write(paint(cells, up, *gaze))
                    stream.flush()
                    last = gaze
                buffer = buffer[reports[-1].end():]

            # Anything that is not a mouse report is the user starting to type.
            leftover = _MOUSE_RE.sub(b"", buffer)
            if leftover and not leftover.startswith(b"\033["):
                typed = leftover
                break
            buffer = leftover
    except (OSError, ValueError):
        pass
    finally:
        restore()
        try:
            atexit.unregister(restore)
        except Exception:
            pass

    try:
        return typed.decode("utf-8", "ignore")
    except Exception:
        return ""


def _cursor_row(fd: int, stream, timeout: float = 0.25) -> int | None:
    """Ask the terminal where the cursor is (`ESC[6n` -> `ESC[row;colR`).

    Asked once, *before* mouse tracking is switched on: afterwards the reply
    would arrive interleaved with motion reports on the same stdin. The screen
    height is not a substitute — at launch the content is usually shorter than
    the window, so the cursor is nowhere near the bottom.
    """
    try:
        stream.write("\033[6n")
        stream.flush()
    except (ValueError, OSError):
        return None

    buf = b""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not select.select([fd], [], [], 0.05)[0]:
            continue
        buf += os.read(fd, 64)
        match = re.search(rb"\033\[(\d+);(\d+)R", buf)
        if match:
            return int(match.group(1))
    return None
