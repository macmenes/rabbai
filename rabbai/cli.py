"""`rabbi` — RabbAI in the terminal.

A streaming chat REPL. The question is typed into a box that draws itself
(`prompt.py`); the model's thinking is shown on a single line that collapses
to a two-line résumé when the answer starts (`thinking.py`); the answer
streams in wrapped to the terminal.

Slash commands are listed by /help.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

from . import art, eyes, firstrun, quotes
from .bidi import (
    for_terminal,
    for_terminal_styled,
    has_rtl,
    terminal_needs_reordering,
    to_display,
)
from .config import config
from .db import db
from .llm import (LLMError, client, siddur_page_images, siddur_pages_available,
                  siddur_lookup, SIDDUR_INDEX, SIDDUR_FIRST_PAGE, SIDDUR_LAST_PAGE)
from .prompt import History, PromptBox, raw_capable
from .prompts import build_system_prompt
from .router import classify
from .sefaria import SefariaError, sefaria
from .siddur import corpus as siddur_corpus
from .study import MODES, session
from .thinking import SPINNER, Thinking
from .zmanim import ZmanimError, zmanim

# ---------- terminal styling ----------

_NO_COLOR = bool(os.environ.get("NO_COLOR")) or not sys.stdout.isatty()


def _c(code: str) -> str:
    return "" if _NO_COLOR else code


RESET = _c("\033[0m")
DIM = _c("\033[2m")
BOLD = _c("\033[1m")
ITALIC = _c("\033[3m")
TEKHELET = _c("\033[38;5;31m")
AMBER = _c("\033[38;5;137m")
CRIMSON = _c("\033[38;5;131m")
GREY = _c("\033[38;5;245m")

HEBREW_RE = re.compile(r"[֐-׿]")


def width() -> int:
    return min(shutil.get_terminal_size((80, 24)).columns, 96)


def rule(char: str = "─") -> str:
    return f"{DIM}{char * width()}{RESET}"


#: `/page 22`, or `page 22`, appearing anywhere in an ordinary sentence.
#: Ranges and lists are allowed so it matches what `/page` itself accepts.
_EMBEDDED_PAGE_RE = re.compile(
    r"(?:^|\s)/?pages?\s+(\d{1,4}(?:\s*[-,]\s*\d{1,4})*)\b", re.IGNORECASE
)


def _embedded_page(line: str) -> tuple[str, str] | None:
    """Pull a page reference out of a sentence.

    Returns (page spec, the sentence with the reference removed) or None.
    Only fires on an explicit "/page N" — a bare "page 22" is left alone,
    because "the page 22 you mentioned" is a sentence, not a command.
    """
    if "/page" not in line.lower():
        return None
    match = _EMBEDDED_PAGE_RE.search(line)
    if not match:
        return None
    spec = re.sub(r"\s+", "", match.group(1))
    remainder = (line[: match.start()] + " " + line[match.end():]).strip()
    return spec, remainder


#: Word wrap measured in screen columns. Lives in `art`, next to the column
#: measurement it depends on, and is used here for anything that has to be
#: sized before it is printed — the streaming `Wrapper` cannot help with that,
#: since it writes as it goes and a centred line must be measured whole first.
_wrap_plain = art.wrap


def _center(text: str, w: int | None = None) -> str:
    """Centre a line within w columns, measured as the terminal will draw it."""
    if w is None:
        w = width()
    pad = max(0, w - art.visible_len(text))
    return " " * (pad // 2) + text


def banner() -> str:
    """The rabbi and the wordmark. Lives in `art.py`."""
    return art.banner(width=width(), colour=not _NO_COLOR)


class Wrapper:
    """Streaming word-wrapper.

    Tokens arrive mid-word, so we buffer until whitespace and only then decide
    whether the next word fits on the current line.

    Hebrew forces a second buffer. Reordering a right-to-left run for a
    terminal without bidi (see `bidi.py`) can only be done once the whole line
    is known — the words of a Hebrew phrase print in reverse order, so the last
    word of the line changes where the first one lands. So the current line is
    held in `line` and redrawn in place on every word. For a line with no
    Hebrew the redraw is byte-identical to what streaming produced, and the
    typing effect is unchanged.
    """

    def __init__(self, indent: str = "  "):
        self.indent = indent
        self.col = 0
        self.buf = ""
        self.line = ""
        self.limit = width() - len(indent)
        self.reorder = terminal_needs_reordering()

    def feed(self, text: str) -> None:
        for ch in text:
            if ch == "\n":
                self._flush_word()
                self._end_line()
            elif ch.isspace():
                self._flush_word()
                if self.col:
                    self.line += ch
                    self.col += 1
                    self._redraw()
            else:
                self.buf += ch
        sys.stdout.flush()

    def _flush_word(self) -> None:
        if not self.buf:
            return
        word = self.buf
        self.buf = ""
        if self.col + len(word) > self.limit and self.col:
            self._end_line()
        self.line += word
        self.col += len(word)
        self._redraw()

    def _render(self, line: str) -> str:
        """Reorder for display, then colour the Hebrew."""
        if self.reorder and has_rtl(line):
            line = to_display(line)
        # Colour whole runs rather than words: after reordering, a run is what
        # is visually contiguous, and colouring per word would split it.
        out, i = [], 0
        while i < len(line):
            if HEBREW_RE.match(line[i]):
                j = i
                while j < len(line) and (HEBREW_RE.match(line[j]) or line[j].isspace()):
                    j += 1
                # Trailing spaces belong outside the colour run.
                run = line[i:j]
                stripped = run.rstrip()
                out.append(f"{AMBER}{stripped}{RESET}" + run[len(stripped):])
                i = j
            else:
                out.append(line[i])
                i += 1
        return "".join(out)

    def _redraw(self) -> None:
        if self.reorder:
            # Rewrite the whole line: a right-to-left run can shift characters
            # already on screen, so appending is not enough.
            sys.stdout.write("\r\033[K" + self.indent + self._render(self.line))
        else:
            sys.stdout.write("\r" + self.indent + self._render(self.line))
        sys.stdout.flush()

    def _end_line(self) -> None:
        sys.stdout.write("\n" + self.indent)
        self.line = ""
        self.col = 0

    def close(self) -> None:
        self._flush_word()
        sys.stdout.write("\n")
        sys.stdout.flush()


def say(text: str, colour: str = "", center: bool = False) -> None:
    # `for_terminal_styled`, not `for_terminal`: callers pass strings that
    # already carry ANSI codes, and reordering those as if they were text
    # scrambles the escape sequences themselves.
    line = f"{colour}{for_terminal_styled(text)}{RESET}"
    if center:
        print(_center(line))
    else:
        print(f"  {line}")


def warn(text: str) -> None:
    say(text, CRIMSON)


# ---------- the REPL ----------


class Rabbi:
    def __init__(self, mode: str = "chat", ref: str = ""):
        self.mode = mode if mode in MODES else "chat"
        self.ref = ref
        self.prayer = ""
        self.conversation_id: int | None = None
        self.quote: quotes.Quote | None = None
        # One history for the session, shared by every box the REPL draws, so
        # that a question asked three turns ago is still on the Up key.
        self.history = History()

    # -- streaming a turn ---------------------------------------------------

    def turn(self, message: str, images: list | None = None) -> None:
        routing = classify(message, self.mode)
        # Mirrors the rule in `Session.prepare`: a turn carrying page images
        # goes to the vision model whatever the router made of the wording.
        tier = "vision" if images and config.vision_model else routing.tier
        label = f"{self.mode}"
        if self.ref:
            label += f" · {self.ref}"
        if self.prayer:
            label += f" · {self.prayer}"
        print()
        print(f"  {TEKHELET}{config.model_for(tier)}{RESET} {DIM}{label}{RESET}")

        wrapper = Wrapper()
        started_content = False
        error: str | None = None
        truncated_note = ""

        # The thinking gets one line, rewritten in place, and a short résumé
        # when the answer starts. See `thinking.py` for why.
        thought = Thinking(
            config.thinking, colour=not _NO_COLOR, width=width, stream=sys.stdout
        )

        import time as _time
        import threading as _threading
        _t0 = _time.monotonic()
        _first_event = _threading.Event()

        def _wait_indicator() -> None:
            while not _first_event.is_set():
                elapsed = _time.monotonic() - _t0
                if elapsed < 1:
                    _time.sleep(0.1)
                    continue
                i = int(elapsed * 8) % len(SPINNER)
                sys.stdout.write(
                    f"\r  {DIM}{SPINNER[i]} waiting… {elapsed:.0f}s{RESET}\033[K"
                )
                sys.stdout.flush()
                _time.sleep(0.12)

        _waiter = _threading.Thread(target=_wait_indicator, daemon=True)
        _waiter.start()

        def _stop_waiting() -> None:
            """Retire the spinner before anything else writes to the line.

            Setting the event is not enough on its own: the thread can be
            mid-sleep and land one more frame on top of whatever replaced it.
            """
            if not _first_event.is_set():
                _first_event.set()
                _waiter.join(timeout=0.5)

        try:
            for event in session.stream(
                message,
                mode=self.mode,
                ref=self.ref,
                prayer=self.prayer,
                conversation_id=self.conversation_id,
                images=images,
            ):
                _stop_waiting()

                kind = event.get("type")

                if kind == "start":
                    self.conversation_id = event["conversation_id"]

                elif kind == "reasoning":
                    if not started_content:
                        thought.feed(event["text"])

                elif kind == "tool":
                    # The rabbi went and looked something up. Say so — an
                    # answer that quietly appeared after a four-second pause
                    # reads as a stall, and the source it consulted is worth
                    # seeing.
                    thought.close(summarise=False)
                    sys.stdout.write("\r\033[K")
                    print(f"  {GREY}⟢ {event.get('note') or event.get('name', '')}{RESET}")
                    # Each tool round thinks again, and the next round's
                    # thinking deserves its own line rather than appending to
                    # the one already collapsed above.
                    thought = Thinking(
                        config.thinking, colour=not _NO_COLOR, width=width,
                        stream=sys.stdout,
                    )
                    wrapper = Wrapper()
                    started_content = False

                elif kind == "content":
                    if not started_content:
                        if thought.active:
                            thought.close()
                        else:
                            sys.stdout.write("\r\033[K")
                        sys.stdout.flush()
                        sys.stdout.write("  ")
                        started_content = True
                    wrapper.feed(event["text"])

                elif kind == "done":
                    usage = event.get("usage") or {}
                    if started_content:
                        wrapper.close()
                    if usage.get("completion_tokens"):
                        print(
                            f"  {DIM}{usage.get('prompt_tokens', 0)} in / "
                            f"{usage['completion_tokens']} out · {event.get('model', '')}{RESET}"
                        )

                elif kind == "truncated":
                    truncated_note = event.get("message", "")

                elif kind == "error":
                    error = event.get("message", "unknown error")

        except LLMError as exc:
            _stop_waiting()
            thought.abandon()
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            error = str(exc)
        except KeyboardInterrupt:
            _stop_waiting()
            thought.abandon()
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            if started_content:
                wrapper.close()
            say("(interrupted)", DIM)
            return

        # A turn that thought and then failed leaves the live line on screen;
        # the résumé of reasoning that produced nothing is not worth keeping.
        if thought.active:
            thought.abandon() if error else thought.close()

        if truncated_note:
            say(truncated_note, AMBER)

        if error:
            if started_content:
                wrapper.close()
            print()
            warn(error)

    # -- slash commands -----------------------------------------------------

    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to exit the REPL."""
        parts = line[1:].strip().split(maxsplit=1)
        cmd = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"quit", "exit", "q"}:
            return False

        if cmd in {"help", "h", "?"}:
            self.help()

        elif cmd == "mode":
            if arg in MODES:
                self.mode = arg
                say(f"mode → {arg}", TEKHELET)
            else:
                say(f"modes: {', '.join(MODES)} (current: {self.mode})", DIM)

        elif cmd == "ref":
            if arg:
                self.ref = arg
                say(f"ref → {arg}", TEKHELET)
            elif self.ref:
                say(f"ref: {self.ref}  (/ref clear to unset)", DIM)
            else:
                say("no ref set", DIM)
            if arg.lower() in {"clear", "none", "-"}:
                self.ref = ""
                say("ref cleared", DIM)

        elif cmd == "daven":
            self.set_prayer(arg)

        elif cmd == "siddur":
            self.show_prayer(arg or self.prayer)

        elif cmd == "page":
            self.show_page(arg)

        elif cmd == "look":
            self.look_prayer(arg)

        elif cmd == "parsha":
            self.show_parsha()

        elif cmd in {"shabbat", "shabbos", "zmanim"}:
            self.show_shabbat(refresh=arg.lower() in {"refresh", "-r"})

        elif cmd == "quote":
            self.show_quote(quotes.random_quote(exclude=self.quote))
            print()

        elif cmd == "today":
            self.show_today()

        elif cmd == "text":
            self.show_text(arg or self.ref)

        elif cmd == "study":
            self.start_parsha_study()

        elif cmd == "floor":
            self.log_floor(arg)

        elif cmd == "streak":
            say(f"{db.streak()} days on the daily floor", TEKHELET)

        elif cmd == "new":
            self.conversation_id = None
            say("new conversation", DIM)

        elif cmd in {"continue", "resume"}:
            self.continue_last()

        elif cmd in {"history", "log"}:
            self.show_history()

        elif cmd == "stats":
            self.show_stats()

        elif cmd == "prompt":
            print(rule())
            print(build_system_prompt(self.mode, context="")[:4000])
            print(rule())

        else:
            say(f"unknown command: /{cmd}  (/help)", DIM)

        return True

    #: Grouped so the list reads as sections rather than as thirty flat rows.
    HELP = (
        ("learning", [
            ("/study", "load this week's parsha and start learning it"),
            ("/parsha", "this week's parsha and its aliyot"),
            ("/text [ref]", "print a passage with Rashi"),
            ("/ref <ref>", "set the text under study (e.g. Deuteronomy 11:26-12:10)"),
            ("/mode <name>", f"switch mode: {', '.join(MODES)}"),
        ]),
        ("siddur", [
            ("/page <N> [msg]", f"open Siddur page {SIDDUR_FIRST_PAGE}-{SIDDUR_LAST_PAGE} (ranges OK), with an optional question"),
            ("/look <prayer>", "find a prayer by name and open its page"),
            ("/daven <prayer>", "put a prayer under study"),
            ("/siddur <prayer>", "print a prayer's text"),
        ]),
        ("the day", [
            ("/shabbat", "candle lighting and havdalah"),
            ("/today", "the full daily learning calendar"),
            ("/quote", "another line of Torah"),
            ("/floor [a s v]", "log the daily floor — modeh ani, shema, avot"),
            ("/streak", "current streak"),
        ]),
        ("session", [
            ("/new", "start a fresh conversation"),
            ("/resume", "resume the last conversation"),
            ("/history", "recent conversations"),
            ("/stats", "energy and token totals"),
            ("/prompt", "show the assembled system prompt"),
            ("/quit", "leave"),
        ]),
    )

    def help(self) -> None:
        print()
        for heading, rows in self.HELP:
            print(f"  {GREY}{heading}{RESET}")
            for name, description in rows:
                print(f"    {TEKHELET}{name:<17}{RESET}{DIM}{description}{RESET}")
            print()

    def show_shabbat(self, refresh: bool = False) -> None:
        try:
            s = zmanim.shabbat(refresh=refresh)
        except ZmanimError as exc:
            warn(str(exc))
            return
        print()
        say(f"{BOLD}{s.parasha}{RESET}  {AMBER}{s.parasha_he}{RESET}  {DIM}{s.hdate}{RESET}")
        if s.location:
            say(f"{DIM}{s.location}{RESET}")
        print(rule())
        say(f"{TEKHELET}candle lighting{RESET}  {s.candles_text}")
        say(f"{TEKHELET}havdalah{RESET}         {s.havdalah_text}")
        when = s.countdown()
        if when:
            say(f"{DIM}{when}{RESET}")
        if s.torah:
            say(f"{DIM}Torah: {s.torah}{RESET}")
        if s.haftarah:
            say(f"{DIM}Haftarah: {s.haftarah}{RESET}")
        for note in s.notes:
            say(f"{AMBER}{note}{RESET}")
        print()

    def show_today(self) -> None:
        """The daily learning cycles — off the launch screen, on demand here."""
        try:
            cal = sefaria.calendar()
        except SefariaError as exc:
            warn(str(exc))
            return
        skip = {"Parashat Hashavua", "Haftarah", "Haftarah (A)", "Haftarah (S)"}
        rows = [item for item in cal if item["title"] not in skip and item["value"]]
        if not rows:
            say("nothing on the calendar", DIM)
            return
        # Pad to the longest title actually present: the calendar carries names
        # as long as "Daily Rambam (3 Chapters)", and a fixed column runs them
        # straight into their value.
        pad = max(len(item["title"]) for item in rows) + 2
        print()
        for item in rows:
            say(f"{TEKHELET}{item['title']:<{pad}}{RESET}{item['value']}")
        print()

    def show_parsha(self) -> None:
        try:
            p = sefaria.parsha()
        except SefariaError as exc:
            warn(str(exc))
            return
        print()
        say(f"{BOLD}{p.name}{RESET}  {AMBER}{p.he_name}{RESET}  {DIM}{p.ref}{RESET}")
        for i, aliyah in enumerate(p.aliyot, start=1):
            say(f"{i}. {aliyah}", DIM)
        if p.haftarah:
            say(f"Haftarah: {p.haftarah}", DIM)
        print()

    def start_parsha_study(self) -> None:
        try:
            p = sefaria.parsha()
        except SefariaError as exc:
            warn(str(exc))
            return
        self.ref = p.aliyot[0] if p.aliyot else p.ref
        self.mode = "learning"
        self.conversation_id = None
        say(f"learning → {self.ref}  ({p.name})", TEKHELET)
        self.turn("Walk me through this, verse by verse.")

    def show_text(self, ref: str) -> None:
        if not ref:
            say("usage: /text <reference>", DIM)
            return
        try:
            passage = sefaria.text(ref)
            rashi = sefaria.rashi_on(ref)
        except SefariaError as exc:
            warn(str(exc))
            return
        if passage.is_empty:
            warn(f"nothing found for {ref!r}")
            return
        print()
        say(f"{BOLD}{passage.ref}{RESET}  {AMBER}{passage.he_ref}{RESET}")
        print(rule())
        for i, (he, en) in enumerate(zip(passage.hebrew, passage.english), start=1):
            print(f"  {DIM}{i}{RESET} {AMBER}{for_terminal(he)}{RESET}")
            wrapper = Wrapper(indent="    ")
            wrapper.feed(en)
            wrapper.close()
        if not rashi.is_empty:
            print(rule())
            say(f"{BOLD}Rashi{RESET}")
            for comment in rashi.english[:6]:
                wrapper = Wrapper(indent="    ")
                wrapper.feed("• " + comment)
                wrapper.close()
        print()

    def set_prayer(self, arg: str) -> None:
        """/daven <prayer> — put a prayer under study for the coming turns."""
        if arg.lower() in {"clear", "none", "-", "off"}:
            self.prayer = ""
            self.mode = "chat"
            say("prayer cleared", DIM)
            return

        if not arg:
            if self.prayer:
                say(f"davening: {self.prayer}  (/daven clear to unset)", DIM)
            else:
                say("usage: /daven <prayer>   e.g. /daven modeh ani", DIM)
            return

        book = siddur_corpus()
        if book is None:
            say("no siddur corpus — run: python -m rabbai.siddur fetch", CRIMSON)
            return

        section = book.find_nusach(arg)
        if section is None:
            say(f"no prayer matching {arg!r}", CRIMSON)
            return
        hits = book.search(arg, limit=5)
        self.prayer = section.ref
        self.mode = "davening"
        say(f"davening → {section.title}  ({section.nusach})", TEKHELET)
        others = [h.title for h in hits if h.ref != section.ref]
        if others:
            say("also: " + "; ".join(others), DIM)

    def look_prayer(self, arg: str) -> None:
        """/look <prayer> — find a prayer by name, load its Siddur page image."""
        if not arg:
            say("usage: /look <prayer name>  e.g. /look shema, /look birkat hamazon", DIM)
            return

        page = siddur_lookup(arg)
        if page is None:
            say(f"no match for {arg!r}. Try: shema, amidah, birkat hamazon, hallel, etc.", CRIMSON)
            return

        say(f"found: {arg} → page {page}", TEKHELET)
        self.show_page(str(page))

    def show_page(self, arg: str) -> None:
        """/page <N> [message] — send Siddur page N with an optional question."""
        if not arg:
            say(f"usage: /page <{SIDDUR_FIRST_PAGE}-{SIDDUR_LAST_PAGE}> [your question]", DIM)
            return

        # Split the page spec (first token(s) that are numbers/ranges)
        # from the rest of the message.
        # e.g. "/page 17 I'm learning the korbanot" → page 17, msg "I'm learning the korbanot"
        #      "/page 17-19 what are these?"         → pages 17-19, msg "what are these?"
        parts = arg.split(None, 1)
        page_spec = parts[0]
        user_msg = parts[1] if len(parts) > 1 else ""

        # Parse page numbers from the page spec (supports N, N-M, N,M)
        pages: list[int] = []
        for part in page_spec.split(","):
            part = part.strip()
            if "-" in part:
                lo, _, hi = part.partition("-")
                try:
                    lo_i, hi_i = int(lo), int(hi)
                except ValueError:
                    warn(f"bad range: {part}")
                    return
                if lo_i > hi_i:
                    lo_i, hi_i = hi_i, lo_i
                pages.extend(range(lo_i, hi_i + 1))
            else:
                try:
                    pages.append(int(part))
                except ValueError:
                    # Maybe the user typed "/page 17 I'm learning..." without a space
                    # after the number. Try to extract the leading number.
                    num = ""
                    for ch in part:
                        if ch.isdigit():
                            num += ch
                        else:
                            break
                    if num:
                        pages.append(int(num))
                        user_msg = part[len(num):].strip() + (" " + user_msg if user_msg else "")
                    else:
                        warn(f"not a page number: {part}")
                        return

        if not pages:
            say("no pages parsed", DIM)
            return

        # No scans on this machine is the ordinary case for a fresh install —
        # they are not distributed with the program — and it is not an error.
        # The page number alone is still worth something: it tells the rabbi
        # where in the siddur you are, and it can find that text and quote it.
        if not siddur_pages_available():
            self.page_without_vision(pages, user_msg)
            return

        images: list[Path] = []
        for p in pages:
            try:
                imgs = siddur_page_images(p)
            except (ValueError, FileNotFoundError) as exc:
                warn(str(exc))
                return
            images.extend(imgs)

        if not config.vision_model:
            # No model with eyes is configured. Uploading 580KB of PNG to a
            # text-only model produced an answer that read as if the page had
            # been examined and was written entirely from memory — the worst
            # possible outcome for liturgy. Say what is true, use the tools.
            self.page_without_vision(pages, user_msg)
            return

        if len(images) > config.max_images:
            warn(
                f"too many images ({len(images)}), sending the first "
                f"{config.max_images}"
            )
            images = images[: config.max_images]

        page_str = ", ".join(str(p) for p in pages)
        say(
            f"loading page{'s' if len(pages) > 1 else ''}: {page_str} "
            f"({len(images)} images → {config.vision_model})",
            TEKHELET,
        )

        if user_msg:
            msg = f"Siddur page {page_str}. {user_msg}"
        elif len(pages) == 1:
            msg = f"Look at Siddur page {pages[0]} (Hebrew on the right, English on the left) and tell me what's on it."
        else:
            msg = f"Look at Siddur pages {page_str} (each page has Hebrew + English) and tell me what's on them."

        self.turn(msg, images=images)

    def page_without_vision(self, pages: list[int], user_msg: str) -> None:
        """Handle /page when nothing here can actually look at the page.

        Either there are no scans on this machine — the ordinary case, since
        they are not distributed — or no vision model is configured. The page
        number is still worth something: it says where in the siddur the
        student is, which is enough to find the same text and quote it.
        """
        page_str = ", ".join(str(p) for p in pages)
        known = [name for name, p in SIDDUR_INDEX.items() if p in pages]
        why = ("no siddur scans on this machine" if not siddur_pages_available()
               else "no vision model configured")
        say(f"page {page_str} — {why}, finding the text instead", DIM)

        hint = (
            f"The student is looking at page {page_str} of the Siddur "
            f"Tehillat Hashem (Nusach Ari, Kehot)."
        )
        if known:
            hint += f" That page carries: {', '.join(sorted(set(known)))}."
        hint += (
            " You cannot see the page. Find the prayer with your tools and quote"
            " the vocalized text, citing the page so it can be followed in the book."
        )
        self.turn(f"{hint} {user_msg}".strip() if user_msg else hint)

    def show_prayer(self, arg: str) -> None:
        """/siddur <prayer> — print the text without spending a turn on it."""
        book = siddur_corpus()
        if book is None:
            say("no siddur corpus — run: python -m rabbai.siddur fetch", CRIMSON)
            return
        if not arg:
            say("usage: /siddur <prayer>", DIM)
            return

        section = book.find(arg)
        if section is None:
            say(f"no prayer matching {arg!r}", CRIMSON)
            return

        print()
        say(f"{BOLD}{section.title}{RESET}  {DIM}{section.nusach}{RESET}")
        print(rule())
        self._print_section(section)

        for match in book.counterparts(section):
            print(rule())
            say(f"{BOLD}{match.title}{RESET}  {DIM}{match.nusach} — translation{RESET}")
            self._print_section(match)
        print()

    def _print_section(self, section, limit: int = 40) -> None:
        for seg in section.segments[:limit]:
            if seg.kind == "instruction":
                note = seg.english or seg.hebrew
                wrapper = Wrapper(indent="    ")
                wrapper.feed(f"[{note}]")
                wrapper.close()
                continue
            if seg.hebrew:
                print(f"  {AMBER}{for_terminal(seg.hebrew)}{RESET}")
            if seg.english:
                wrapper = Wrapper(indent="    ")
                wrapper.feed(seg.english)
                wrapper.close()
        if len(section.segments) > limit:
            say(f"… {len(section.segments) - limit} more lines", DIM)

    def log_floor(self, arg: str) -> None:
        """/floor with no argument logs all three; otherwise pass letters."""
        letters = (arg or "asv").lower()
        db.log_prayer(
            modeh_ani="a" in letters or "m" in letters,
            shema="s" in letters,
            avot="v" in letters,
        )
        say(f"logged · streak {db.streak()} days", TEKHELET)

    def show_history(self) -> None:
        rows = db.list_conversations(limit=12)
        if not rows:
            say("nothing yet", DIM)
            return
        print()
        for row in rows:
            title = (row["title"] or "untitled")[:52]
            print(
                f"  {DIM}{row['updated_at'][:16]}{RESET}  {TEKHELET}{row['mode']:<9}{RESET}"
                f"{title} {DIM}({row['message_count']} msgs){RESET}"
            )
        print()

    def continue_last(self) -> None:
        """Resume the most recent conversation that has messages."""
        rows = db.list_conversations(limit=1)
        if not rows:
            say("no conversations to continue", DIM)
            return
        conv = rows[0]
        if conv["message_count"] == 0:
            say("last conversation was empty", DIM)
            return
        self.conversation_id = conv["id"]
        title = conv["title"] or "untitled"
        say(f"continuing: {title} ({conv['message_count']} msgs)", TEKHELET)

    def show_stats(self) -> None:
        e = db.energy_totals()
        print()
        say(f"{BOLD}{e['messages']}{RESET} answers")
        say(f"{e['prompt_tokens']:,} tokens in · {e['completion_tokens']:,} out", DIM)
        if e["joules"]:
            say(f"{e['joules']:.1f} J · {e['carbon_g']:.3f} g CO₂e", DIM)
        else:
            say("energy is only reported on non-streaming calls", DIM)
        say(f"streak: {db.streak()} days", DIM)
        print()

    # -- main loop ----------------------------------------------------------

    def welcome(self) -> None:
        """The launch screen: this week's parsha, when Shabbat is, one quote.

        Everything else the calendar knows — daf yomi, the Rambam cycle, the
        aliyot breakdown — is a `/today` away. On launch it was six lines of
        noise between the user and the prompt.
        """
        # Fetched once and handed to both: one Hebcal call answers what is
        # read this week and when the week turns.
        try:
            shabbat = zmanim.shabbat()
        except ZmanimError:
            shabbat = None

        self.show_parsha_line(shabbat)
        self.show_shabbat_line(shabbat)
        self.show_quote()
        print()

    def show_parsha_line(self, shabbat=None) -> None:
        """Parashat Re'eh · פרשת ראה — one line, name and range."""
        name = he_name = ref = ""
        if shabbat is not None:
            name, he_name, ref = shabbat.parasha, shabbat.parasha_he, shabbat.torah

        if not name:
            try:
                p = sefaria.parsha()
                name, he_name, ref = f"Parashat {p.name}", p.he_name, p.ref
            except SefariaError:
                return

        print()
        line = f"{BOLD}{name}{RESET}"
        if he_name:
            line += f"  {AMBER}{he_name}{RESET}"
        say(line, center=True)
        if ref:
            say(f"{DIM}{ref}{RESET}", center=True)

    def show_shabbat_line(self, s=None) -> None:
        """Shabbat · candles 7:46 pm · havdalah 8:48 pm · in 4 days

        Written as one line where it fits and broken in two where it does not,
        rather than left to the terminal to wrap — a hard wrap lands mid-word
        and drops the second half hard against the left margin, which undoes
        the centring the rest of the screen is built on.
        """
        if s is None or s.is_empty:
            return

        # Tekhelet only while it is actually Shabbat; dim the rest of the week.
        head = (TEKHELET if s.phase() == "during" else DIM) + "Shabbat" + RESET
        sep = f"  {GREY}·{RESET}  "

        times = []
        if s.candles_text:
            times.append(f"{DIM}candles{RESET} {s.candles_text}")
        if s.havdalah_text:
            times.append(f"{DIM}havdalah{RESET} {s.havdalah_text}")
        when = s.countdown()

        limit = width() - 2
        one_line = sep.join([head, *times] + ([f"{DIM}{when}{RESET}"] if when else []))

        print()
        if art.visible_len(one_line) <= limit:
            say(one_line, center=True)
        else:
            say(sep.join([head, *times]), center=True)
            if when:
                say(f"{DIM}{when}{RESET}", center=True)
        if s.notes:
            say(f"{DIM}{' · '.join(s.notes)}{RESET}", center=True)

    def show_quote(self, quote=None) -> None:
        """One line of Torah, Hebrew above English, attribution beneath."""
        q = quote or quotes.daily()
        limit = min(width() - 6, 68)
        print()
        for line in _wrap_plain(q.hebrew, limit):
            say(f"{AMBER}{line}{RESET}", center=True)
        for line in _wrap_plain(q.english, limit):
            say(f"{ITALIC}{GREY}{line}{RESET}", center=True)
        say(f"{DIM}— {q.source}{RESET}", center=True)
        self.quote = q

    def box(self) -> PromptBox:
        """The input box, relabelled every turn so its borders stay current."""
        hint = "/help"
        if self.prayer:
            hint += "  ·  /daven clear"
        elif self.ref:
            hint += "  ·  /new"
        else:
            hint += "  ·  /study  ·  /page N"

        # Bottom right: what the next message will actually do.
        badge = self.mode
        if self.ref:
            badge += f" · {self.ref}"
        elif self.prayer:
            badge += f" · {self.prayer}"

        streak = db.streak()
        return PromptBox(
            title=f"{config.model_deep} · neuralwatt",
            note=f"{streak} day streak" if streak else "",
            hint=hint,
            badge=badge,
            colour=not _NO_COLOR,
            max_width=width(),
            history=self.history,
        )

    def run(self) -> int:
        print(banner())
        # Fix where the eyes are on screen now, before anything else prints.
        eye_row = eyes.anchor()

        problems = config.validate()
        for problem in problems:
            warn(problem)
        if any("NEURALWATT_API_KEY" in p for p in problems):
            return 1

        try:
            self.welcome()
        except (SefariaError, ZmanimError):
            print()  # offline is survivable; the prompt still works

        # The rabbi watches the pointer until something is typed; whatever
        # that was becomes the start of the first question.
        pending = ""
        try:
            pending = eyes.watch(width(), eye_row=eye_row)
        except Exception:
            pending = ""  # a party trick must never stop the app starting

        interrupts = 0
        while True:
            # Rebuilt each turn so the borders reflect the mode, ref and streak
            # as they are now — and built once, since assembling it costs a
            # database read.
            box = self.box()
            try:
                line = box.ask(prefill=pending).strip()
                pending = ""
            except EOFError:
                break
            except KeyboardInterrupt:
                # One Ctrl-C abandons the half-typed line; two in a row leave.
                interrupts += 1
                if interrupts >= 2:
                    break
                say("ctrl-c again to leave", DIM)
                continue

            interrupts = 0
            if not line:
                continue

            # The box drew its own blank line above itself and took it away
            # again on submit; the transcript line wants the same air.
            print()
            print(box.echo(line))

            if line.startswith("/"):
                if not self.command(line):
                    break
                continue

            # "tell me about Ana BeKoach on /page 22" is a request to open the
            # page, not a sentence about one. A slash command only fires at the
            # start of a line, so without this the page is silently ignored and
            # the model answers as if it had been shown something.
            embedded = _embedded_page(line)
            if embedded:
                pages, remainder = embedded
                self.show_page(f"{pages} {remainder}".strip())
                continue

            self.turn(line)

        print()
        say("לְהִתְרָאוֹת", DIM)
        return 0


def _setup_readline() -> None:
    """History for the fallback input path only.

    When the box drives the terminal itself it keeps the same file, and two
    owners would fight over it: readline reads the file at start-up and writes
    its own copy back at exit, which would drop everything the editor appended
    in between.
    """
    if raw_capable():
        return
    try:
        import readline  # noqa: F401
    except ImportError:
        return
    history = Path.home() / ".rabbai_history"
    try:
        readline.read_history_file(history)
    except OSError:
        pass
    readline.set_history_length(2000)
    import atexit

    atexit.register(lambda: _save_history(readline, history))


def _save_history(readline_mod, path: Path) -> None:
    try:
        readline_mod.write_history_file(path)
    except OSError:
        pass


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # `rabbi setup` is a subcommand rather than a flag, because it is the first
    # thing anyone types and "rabbi --setup" reads like an option on a program
    # you are already using. Intercepted before argparse, which would take it
    # for a one-word question.
    if argv and argv[0] == "setup":
        return firstrun.run(argv[1:])

    parser = argparse.ArgumentParser(
        prog="rabbi", description="RabbAI — a Torah study chavruta in the terminal",
        epilog="rabbi setup   configure your key and who is being taught",
    )
    parser.add_argument("question", nargs="*", help="ask one question and exit")
    parser.add_argument("-m", "--mode", default="chat", choices=MODES)
    parser.add_argument("-r", "--ref", default="", help="text under study")
    parser.add_argument("--parsha", action="store_true", help="print this week's parsha and exit")
    parser.add_argument("--serve", action="store_true", help="run the web UI instead")
    parser.add_argument("--check", action="store_true", help="check configuration and exit")
    args = parser.parse_args(argv)

    if args.serve:
        from . import main as serve_main

        serve_main()
        return 0

    if args.check:
        return _check()

    # A fresh install has no profile and usually no key. Walk into setup rather
    # than starting a conversation with a teacher who knows nothing and cannot
    # reach a model — but only when there is somebody there to answer.
    if firstrun.needs_setup() and sys.stdin.isatty() and sys.stdout.isatty():
        if firstrun.run([]) != 0:
            return 1

    rabbi = Rabbi(mode=args.mode, ref=args.ref)

    if args.parsha:
        rabbi.show_parsha()
        return 0

    db.prune_empty_conversations()

    if args.question:
        problems = config.validate()
        if any("NEURALWATT_API_KEY" in p for p in problems):
            warn(problems[0])
            return 1
        try:
            rabbi.turn(" ".join(args.question))
        except BrokenPipeError:
            # `rabbi ... | head` closes the pipe on us; exit quietly.
            _silence_broken_pipe()
            return 0
        return 0

    _setup_readline()
    try:
        return rabbi.run()
    except BrokenPipeError:
        _silence_broken_pipe()
        return 0


def _silence_broken_pipe() -> None:
    """Stop Python printing 'BrokenPipeError' on interpreter shutdown."""
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except OSError:
        pass


def _check() -> int:
    print(banner())
    ok = True
    for problem in config.validate():
        warn(problem)
        ok = False

    try:
        models = client.list_models()
        say(f"provider reachable · {len(models)} models", TEKHELET)
        tiers = [("deep", config.model_deep), ("ops", config.model_ops)]
        if config.vision_model:
            tiers.append(("vision", config.vision_model))
        for tier, name in tiers:
            if name in models:
                say(f"{tier:<6} {name} ✓", DIM)
            else:
                warn(f"{tier} model {name!r} is not in the live catalog")
                ok = False
        if not config.vision_model:
            say("vision  not configured — /page will look the text up instead", DIM)
    except LLMError as exc:
        warn(str(exc))
        ok = False

    try:
        p = sefaria.parsha()
        say(f"sefaria reachable · this week: {p.name}", DIM)
    except SefariaError as exc:
        warn(f"sefaria: {exc}")
        ok = False

    try:
        s = zmanim.shabbat()
        say(
            f"hebcal reachable · {s.location or 'unknown location'} · "
            f"candles {s.candles_text}, havdalah {s.havdalah_text}",
            DIM,
        )
    except ZmanimError as exc:
        warn(f"hebcal: {exc}")
        ok = False

    say(f"database: {config.db_path}", DIM)
    say(f"vault: {config.vault_path or 'not configured'}", DIM)
    print()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
