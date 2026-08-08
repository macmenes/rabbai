"""The launch screen: a rabbi drawn in blocks, and the wordmark under him.

The portrait is a pixel map. Every character cell is one pixel, drawn as a
full block in a mapped colour, so the whole thing is defined by the `_PORTRAIT`
grid below and the `_INK` palette — edit the grid, not the renderer.

Terminal cells are about twice as tall as they are wide, so a grid that is
twice as wide as it is tall comes out roughly square on screen. `_PORTRAIT` is
28x14 for that reason.

Without colour (NO_COLOR, or piped) the same grid renders with density
characters instead, so the shape survives.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata

# ---------------------------------------------------------------------------
# the portrait
# ---------------------------------------------------------------------------

#  #  hat crown      f  face           b  beard        t  tallit
#  =  band / brim    .  eye and mouth  n  nose         T  tallit stripe
#
# The grid is 28 wide and symmetric about the seam between columns 13 and 14.

_PORTRAIT = [
    "          ########          ",
    "         ##########         ",
    "         ##########         ",
    "         ==========         ",
    "    ####################    ",
    "     ==================     ",
    "         ffffffffff         ",
    "        bff.ffff.ffb        ",
    "        bffffnnffffb        ",
    "        bbbff..ffbbb        ",
    "        bbbbbbbbbbbb        ",
    "   tTTtttbbbbbbbbbbtttTTt   ",
    "  tTTtttttbbbbbbbbtttttTTt  ",
    " tTTtttttttbbbbbbtttttttTTt ",
    "tTTtttttttttbbbbtttttttttTTt",
]

#: Each value has to hold against its neighbours, not just look right alone.
#: The beard sits on the tallit, so the two cannot both be white — the beard
#: takes the brightest tone in the picture and the wool falls back to grey.
_INK = {
    "#": 236,  # felt black — a hat, not a void
    "=": 233,  # band and brim underside, one shade under the crown
    "f": 180,  # face
    "n": 173,  # nose, a touch warmer so it catches the light
    ".": 234,  # eyes and mouth
    "b": 255,  # beard
    "t": 248,  # tallit
    "T": 31,   # tekhelet stripe
}

_PLAIN = {
    "#": "█",
    "=": "▓",
    "f": "░",
    "n": "▒",
    ".": " ",
    "b": "▒",
    "t": "░",
    "T": "▓",
}

# ---------------------------------------------------------------------------
# the wordmark
# ---------------------------------------------------------------------------

_WORDMARK = [
    "█▀█ ▄▀█ █▄▄ █▄▄ ▄▀█ █",
    "█▀▄ █▀█ █▄█ █▄█ █▀█ █",
]

#: Columns holding the final "AI" — the two letters the name turns on. They
#: take the tallit's tekhelet so the pun is visible at a glance, and so the
#: wordmark picks up a colour already in the portrait rather than a new one.
_WORDMARK_ACCENT = range(16, 21)

SUBTITLE = "wisdom from the source"


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\033\[[0-9;]*m")


def visible_len(text: str) -> int:
    """Columns a string occupies on screen.

    Not `len`. Escape sequences take no space, and vowelized Hebrew is mostly
    combining marks that stack onto the letter before them — a nikkud-heavy
    line counts nearly double under `len`, which is enough to throw a centred
    quote visibly off axis.
    """
    total = 0
    for ch in _ANSI_RE.sub("", text):
        if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Cf"):
            continue
        total += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return total


def wrap(text: str, limit: int) -> list[str]:
    """Greedy word wrap, measured in screen columns.

    Measuring with `visible_len` rather than `len` is what lets the same
    function wrap vowelized Hebrew — nikkud are combining marks, so a line of
    Hebrew is roughly half as wide as it is long.

    Words stay in logical order; reordering for a right-to-left terminal is
    done per printed line, by the caller, which is the only place it is
    correct to do it. A word longer than `limit` is left whole rather than
    broken — a split Hebrew word is unreadable, an overhanging one is not.
    """
    words = text.split()
    if not words or limit <= 0:
        return []
    lines, current = [], words[0]
    for word in words[1:]:
        if visible_len(current) + 1 + visible_len(word) <= limit:
            current += " " + word
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _colour_enabled(stream=None) -> bool:
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR"):
        return False
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False


def _row(cells: str, colour: bool) -> str:
    """One grid row, run-length coded so each colour change costs one escape.

    Trailing blanks are dropped: they would otherwise widen the line and pull
    it off centre.
    """
    cells = cells.rstrip()
    if not colour:
        return "".join(_PLAIN.get(ch, " ") for ch in cells)

    out: list[str] = []
    ink: int | None = None
    for ch in cells:
        if ch == " ":
            if ink is not None:
                out.append("\033[0m")
                ink = None
            out.append(" ")
            continue
        want = _INK.get(ch, 250)
        if want != ink:
            out.append(f"\033[38;5;{want}m")
            ink = want
        out.append("█")
    if ink is not None:
        out.append("\033[0m")
    return "".join(out)


def portrait(colour: bool | None = None) -> list[str]:
    """The rabbi, one string per line, uncentred."""
    if colour is None:
        colour = _colour_enabled()
    return [_row(row, colour) for row in _PORTRAIT]


def wordmark(colour: bool | None = None) -> list[str]:
    """RABBAI, two lines, uncentred, with the trailing AI in tekhelet."""
    if colour is None:
        colour = _colour_enabled()
    if not colour:
        return list(_WORDMARK)

    plain = "\033[38;5;253m\033[1m"
    accent = f"\033[38;5;{_INK['T']}m\033[1m"
    out = []
    for line in _WORDMARK:
        cells, ink = [], None
        for col, ch in enumerate(line):
            want = accent if col in _WORDMARK_ACCENT else plain
            if want != ink:
                cells.append(want)
                ink = want
            cells.append(ch)
        out.append("".join(cells) + "\033[0m")
    return out


def centre(line: str, width: int) -> str:
    """Pad a line so its visible content sits in the middle of `width`."""
    pad = max(0, (width - visible_len(line)) // 2)
    return " " * pad + line


def _block(lines: list[str], width: int, span: int | None = None) -> list[str]:
    """Centre a group of lines as one block, so they stay aligned to each other.

    `span` is the true width of the artwork — the widest row may be shorter
    than the grid, and centring on the widest row alone would shift the whole
    drawing sideways.
    """
    if span is None:
        span = max((visible_len(l) for l in lines), default=0)
    pad = " " * max(0, (width - span) // 2)
    return [pad + line for line in lines]


def banner(width: int | None = None, colour: bool | None = None) -> str:
    """The whole launch mark: portrait, wordmark, subtitle."""
    if width is None:
        width = min(shutil.get_terminal_size((80, 24)).columns, 96)
    if colour is None:
        colour = _colour_enabled()

    dim = "\033[2m" if colour else ""
    reset = "\033[0m" if colour else ""

    art_span = max(len(row.rstrip()) for row in _PORTRAIT)
    mark_span = max(len(row) for row in _WORDMARK)

    lines: list[str] = [""]
    lines += _block(portrait(colour), width, art_span)
    lines.append("")
    lines += _block(wordmark(colour), width, mark_span)
    lines.append("")
    lines.append(centre(f"{dim}{SUBTITLE}{reset}", width))
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover — visual check
    print(banner())
