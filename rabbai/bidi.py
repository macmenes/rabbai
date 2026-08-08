"""Right-to-left display for terminals that do not implement bidi.

Ghostty, Terminal.app and most others render a string in *logical* order —
the order the characters sit in memory — left to right. Hebrew is stored in
logical order too (first letter read = first codepoint), so on those terminals
a Hebrew line comes out mirrored: the letters of each word run backwards, and
the words themselves run backwards.

The fix is to reorder the text ourselves before writing it, so that reading
the terminal's left-to-right output produces the correct right-to-left result.
This is the Unicode Bidirectional Algorithm; implemented here is the practical
subset that liturgical text needs:

  * strong RTL runs (Hebrew) reversed, LTR runs left alone
  * neutrals (spaces, punctuation) resolved by the runs on either side, so a
    space between two Hebrew words joins the Hebrew and one between Hebrew and
    English does not
  * digits kept left-to-right *inside* Hebrew — "19" stays nineteen, not
    ninety-one
  * paired brackets mirrored, so a parenthesis opens on the correct side

What is deliberately not implemented: explicit embedding overrides (LRE/RLE/
PDF), isolates, and Arabic shaping. None appear in a siddur, and each would
cost more than it earns here.

Correctness note: this must be applied once, to a whole line, immediately
before writing. Applying it twice restores the mirrored text, and applying it
per-word gets the letters right while leaving the word order wrong.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata

# Hebrew, plus the Arabic and presentation blocks, so a stray quotation is not
# left mirrored.
_RTL_RANGES = (
    (0x0590, 0x05FF),  # Hebrew
    (0x0600, 0x06FF),  # Arabic
    (0x0700, 0x074F),  # Syriac
    (0xFB1D, 0xFDFF),  # Hebrew/Arabic presentation forms
    (0xFE70, 0xFEFF),
)

_MIRRORED = {
    "(": ")", ")": "(",
    "[": "]", "]": "[",
    "{": "}", "}": "{",
    "<": ">", ">": "<",
    "«": "»", "»": "«",
}


def has_rtl(text: str) -> bool:
    """True if the string contains any right-to-left character."""
    return any(_is_rtl_char(ch) for ch in text)


def _is_rtl_char(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _RTL_RANGES)


# Simplified bidirectional classes: R (right-to-left), L (left-to-right),
# N (neutral, resolved from context), EN (numeric, always read left-to-right).
def _classify(ch: str) -> str:
    if _is_rtl_char(ch):
        return "R"
    cls = unicodedata.bidirectional(ch)
    if cls in ("R", "AL"):
        return "R"
    if cls == "L":
        return "L"
    if cls in ("EN", "AN"):
        return "EN"
    return "N"


def _resolve(text: str, base: str = "L") -> list[int]:
    """Assign an embedding level to every character.

    Level 0 is left-to-right, 1 is right-to-left, 2 is a number embedded
    inside right-to-left text (reversed back so its digits read normally).
    """
    classes = [_classify(ch) for ch in text]
    n = len(classes)

    # A number takes the direction of the strong character before it, so that
    # "פרק 3" keeps the 3 with the Hebrew rather than flipping to the Latin run.
    for i, cls in enumerate(classes):
        if cls != "EN":
            continue
        prev = next((classes[j] for j in range(i - 1, -1, -1) if classes[j] in ("R", "L")), base)
        classes[i] = "EN_R" if prev == "R" else "EN_L"

    # Neutrals between two runs of the same direction join that direction;
    # otherwise they fall back to the paragraph direction.
    resolved = list(classes)
    i = 0
    while i < n:
        if resolved[i] != "N":
            i += 1
            continue
        j = i
        while j < n and resolved[j] == "N":
            j += 1
        before = next(
            (_strong(resolved[k]) for k in range(i - 1, -1, -1) if _strong(resolved[k])),
            base,
        )
        after = next(
            (_strong(resolved[k]) for k in range(j, n) if _strong(resolved[k])),
            base,
        )
        fill = before if before == after else base
        for k in range(i, j):
            resolved[k] = fill
        i = j

    levels = []
    for cls in resolved:
        if cls == "R":
            levels.append(1)
        elif cls == "EN_R":
            levels.append(2)
        else:  # L, EN_L
            levels.append(0)
    return levels


def _strong(cls: str) -> str:
    if cls in ("R", "EN_R"):
        return "R"
    if cls in ("L", "EN_L"):
        return "L"
    return ""


def to_display(text: str, base: str = "L") -> str:
    """Reorder one line of logical-order text into visual order.

    Feed the result straight to a terminal that lacks bidi support.
    """
    if not text or not has_rtl(text):
        return text

    levels = _resolve(text, base)
    chars = list(text)

    # Mirror paired punctuation that sits inside a right-to-left run — it is
    # about to be reversed, and an unmirrored bracket would point the wrong way.
    for i, ch in enumerate(chars):
        if levels[i] % 2 == 1 and ch in _MIRRORED:
            chars[i] = _MIRRORED[ch]

    # Unicode rule L2: from the highest level down to the lowest odd level,
    # reverse every contiguous run at or above that level.
    highest = max(levels)
    lowest_odd = min((lvl for lvl in levels if lvl % 2), default=None)
    if lowest_odd is None:
        return "".join(chars)

    for level in range(highest, lowest_odd - 1, -1):
        i = 0
        while i < len(chars):
            if levels[i] < level:
                i += 1
                continue
            j = i
            while j < len(chars) and levels[j] >= level:
                j += 1
            chars[i:j] = chars[i:j][::-1]
            i = j

    return "".join(chars)


# --------------------------------------------------------------------------
# when to apply it
# --------------------------------------------------------------------------

#: Terminals known to implement bidi themselves. Reordering for these would
#: double-reverse the text and mirror it right back.
_NATIVE_BIDI = {"mlterm", "konsole"}


def terminal_needs_reordering(stream=None) -> bool:
    """Whether this terminal renders logical order and needs our help.

    `RABBAI_BIDI` overrides: `1`/`0` force it on or off. Default is on for
    an interactive terminal, off when piped — a redirected file should keep
    logical order so the text stays searchable and correct on paste.
    """
    override = os.environ.get("RABBAI_BIDI", "").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        return True
    if override in {"0", "false", "no", "off"}:
        return False

    stream = stream or sys.stdout
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):
        return False

    term = (os.environ.get("TERM_PROGRAM") or "").lower()
    if term in _NATIVE_BIDI:
        return False
    return (os.environ.get("TERM") or "").lower() not in _NATIVE_BIDI


def for_terminal(text: str, stream=None) -> str:
    """`to_display` when the terminal needs it, otherwise the text unchanged."""
    if not text or not has_rtl(text):
        return text
    if not terminal_needs_reordering(stream):
        return text
    return "\n".join(to_display(line) for line in text.split("\n"))


_ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


def for_terminal_styled(text: str, stream=None) -> str:
    """`for_terminal` for a line that already carries ANSI colour codes.

    An escape sequence is not text and must not be reordered — reversing
    ``\\033[38;5;137m`` yields ``m731;5;83[`` on screen, which is exactly the
    mojibake this used to print. So the line is split on its escapes and only
    the visible runs between them are reordered.

    Reordering run by run rather than whole-line is sound here because of how
    colour is applied: a Hebrew phrase is wrapped in its own colour, so a run
    boundary is also a direction boundary and no run spans both scripts.
    """
    if not text or not has_rtl(text):
        return text
    if not terminal_needs_reordering(stream):
        return text

    out: list[str] = []
    pos = 0
    for match in _ANSI_RE.finditer(text):
        chunk = text[pos:match.start()]
        if chunk:
            out.append(for_terminal(chunk, stream))
        out.append(match.group(0))
        pos = match.end()
    tail = text[pos:]
    if tail:
        out.append(for_terminal(tail, stream))
    return "".join(out)
