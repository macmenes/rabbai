"""The input box.

Three things are worth testing and all three are testable without a terminal:
the arithmetic of the borders, the wrapping and caret placement that keep the
text inside them, and the key map. The one thing that needs a real terminal —
raw mode and the escape sequences that come out of it — gets a pty at the end.
"""

import os
import sys

import pytest

from rabbai.art import visible_len
from rabbai.prompt import (
    GUTTER,
    History,
    LineEditor,
    PromptBox,
    layout,
    locate,
    read_key,
    wrap_indices,
)


def box(**kwargs):
    kwargs.setdefault("colour", False)
    kwargs.setdefault("history", History(path=None))
    return PromptBox(**kwargs)


@pytest.fixture
def terminal(monkeypatch):
    """An 80x24 terminal, so geometry is deterministic."""
    monkeypatch.setattr(
        "shutil.get_terminal_size", lambda fallback=None: os.terminal_size((80, 24))
    )


class TestBorders:
    @pytest.mark.parametrize("width", [24, 40, 60, 80, 96])
    def test_borders_are_exactly_the_box_width(self, width):
        b = box(title="model", note="7 day streak", hint="/help", badge="chat")
        assert visible_len(b._top(width)) == width
        assert visible_len(b._bottom(width)) == width

    def test_borders_are_the_right_width_with_no_labels(self):
        b = box()
        assert visible_len(b._top(50)) == 50
        assert visible_len(b._bottom(50)) == 50

    def test_labels_appear_in_their_own_border(self):
        b = box(title="glm-5.2", note="7 day streak", hint="/help", badge="chat")
        assert "glm-5.2" in b._top(96) and "7 day streak" in b._top(96)
        assert "/help" in b._bottom(96) and "chat" in b._bottom(96)
        assert "/help" not in b._top(96)

    def test_corners(self):
        b = box()
        assert b._top(40).startswith("╭") and b._top(40).endswith("╮")
        assert b._bottom(40).startswith("╰") and b._bottom(40).endswith("╯")

    def test_a_narrow_box_drops_the_right_label_first(self):
        b = box(hint="/help · /study · /page N", badge="chat")
        narrow = b._bottom(32)
        assert "/help" in narrow
        assert "chat" not in narrow
        assert visible_len(narrow) == 32

    def test_a_very_narrow_box_drops_both_rather_than_truncating(self):
        b = box(hint="/help · /study · /page N", badge="chat")
        tiny = b._bottom(20)
        assert "/help" not in tiny and "chat" not in tiny
        assert visible_len(tiny) == 20

    def test_colour_does_not_change_the_drawn_width(self):
        plain = box(colour=False, hint="/help", badge="chat")
        lit = box(colour=True, hint="/help", badge="chat")
        assert visible_len(lit._bottom(70)) == visible_len(plain._bottom(70)) == 70
        assert "\033[" in lit._bottom(70)
        assert "\033[" not in plain._bottom(70)


class TestGeometry:
    def test_width_is_capped(self, monkeypatch):
        monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((200, 50)))
        assert box(max_width=96)._width() == 96

    def test_width_follows_a_small_terminal(self, monkeypatch):
        monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((60, 50)))
        assert box(max_width=96)._width() == 60

    def test_width_has_a_floor(self, monkeypatch):
        monkeypatch.setattr("shutil.get_terminal_size", lambda fallback=None: os.terminal_size((10, 50)))
        assert box(max_width=96)._width() == 24

    def test_the_box_never_grows_taller_than_the_screen(self, monkeypatch):
        monkeypatch.setattr(
            "shutil.get_terminal_size", lambda fallback=None: os.terminal_size((80, 6))
        )
        assert box()._max_rows() == 2


class TestWrapping:
    def test_short_text_is_one_row(self):
        assert wrap_indices("shalom", 20) == [(0, 6)]

    def test_empty_text_still_has_a_row(self):
        assert wrap_indices("", 20) == [(0, 0)]

    def test_rows_tile_the_whole_string(self):
        text = "the quick brown fox jumps over the lazy dog " * 3
        rows = wrap_indices(text, 17)
        assert rows[0][0] == 0 and rows[-1][1] == len(text)
        assert all(a[1] == b[0] for a, b in zip(rows, rows[1:]))

    def test_no_row_is_wider_than_the_limit(self):
        text = "the quick brown fox jumps over the lazy dog " * 3
        for start, end in wrap_indices(text, 17):
            assert visible_len(text[start:end].rstrip()) <= 17

    def test_it_breaks_at_spaces_when_it_can(self):
        text = "alpha beta gamma"
        rows = wrap_indices(text, 11)
        assert text[rows[0][0]:rows[0][1]] == "alpha beta "

    def test_a_word_longer_than_the_box_is_broken_mid_word(self):
        """The regression this whole rewrite exists for: a wall of 'd's."""
        text = "d" * 200
        rows = wrap_indices(text, 20)
        assert len(rows) == 10
        assert all(end - start == 20 for start, end in rows)

    def test_newlines_are_hard_breaks(self):
        rows = wrap_indices("one\ntwo", 40)
        assert len(rows) == 2
        assert "one\n" == "one\ntwo"[rows[0][0]:rows[0][1]]

    def test_a_trailing_newline_opens_an_empty_row(self):
        rows = wrap_indices("one\n", 40)
        assert rows[-1] == (4, 4)

    def test_hebrew_is_measured_in_columns_not_codepoints(self):
        """Nikkud are combining marks; counting them would wrap twice as often."""
        pointed = "אָנָּא בְּכֹחַ גְּדֻלַּת יְמִינְךָ תַּתִּיר צְרוּרָה"
        assert len(pointed) > 40
        assert len(wrap_indices(pointed, 40)) == 1


class TestCaret:
    def text_and_rows(self, text, width=10):
        return text, wrap_indices(text, width)

    def test_start_of_line(self):
        text, rows = self.text_and_rows("shalom")
        assert locate(text, rows, 0) == (0, 0)

    def test_end_of_a_short_line(self):
        text, rows = self.text_and_rows("shalom")
        assert locate(text, rows, 6) == (0, 6)

    def test_the_second_row(self):
        text, rows = self.text_and_rows("aaaaaaaaaabbb")
        row, col = locate(text, rows, 12)
        assert (row, col) == (1, 2)

    def test_a_boundary_belongs_to_the_row_below(self):
        """Typing past the edge puts the caret at the start of the next row."""
        text, rows = self.text_and_rows("aaaaaaaaaa")
        assert locate(text, rows, 10) == (0, 10)

    def test_combining_marks_cost_no_columns(self):
        text = "שָׁלוֹם"
        rows = wrap_indices(text, 40)
        _, col = locate(text, rows, len(text))
        assert col == visible_len(text) < len(text)


class TestLayout:
    def test_the_caret_never_lands_on_the_border(self):
        """A full final row would otherwise put the caret where the │ is."""
        rows, caret_row, caret_col, *_ = layout("x" * 10, 10, width=10)
        assert caret_col == 0
        assert caret_row == len(rows) - 1

    def test_it_scrolls_rather_than_growing_past_max_rows(self):
        text = "word " * 100
        rows, caret_row, _, offset, above, below = layout(
            text, len(text), width=20, max_rows=3
        )
        assert len(rows) == 3
        assert offset > 0 and above and not below
        assert 0 <= caret_row < 3

    def test_the_caret_stays_visible_when_scrolled_back(self):
        text = "word " * 100
        rows, caret_row, _, offset, above, below = layout(
            text, 0, width=20, max_rows=3
        )
        assert offset == 0 and not above and below
        assert caret_row == 0


class TestRender:
    def test_every_line_is_exactly_the_box_width(self, terminal):
        b = box(title="glm-5.2", hint="/help", badge="chat")
        lines, _, _ = b.render("a question that is long enough to wrap " * 3, 10)
        assert lines[0] == ""  # the blank line of padding above the box
        for line in lines[1:]:
            assert visible_len(line) == b._width()

    def test_text_is_padded_away_from_the_right_border(self, terminal):
        b = box()
        lines, _, _ = b.render("x", 1)
        assert lines[2].endswith(" │")

    def test_the_caret_sits_after_the_marker(self, terminal):
        b = box()
        _, caret_line, caret_col = b.render("", 0)
        assert (caret_line, caret_col) == (2, GUTTER)

    def test_a_long_line_grows_the_box_instead_of_overflowing(self, terminal):
        b = box()
        short, _, _ = b.render("short", 5)
        long, _, _ = b.render("d" * 300, 300)
        assert len(long) > len(short)
        for line in long[1:]:
            assert visible_len(line) == b._width()

    def test_the_caret_follows_the_text_down(self, terminal):
        b = box()
        _, caret_line, _ = b.render("d" * 300, 300)
        assert caret_line > 2

    def test_scrolled_rows_are_marked(self, monkeypatch):
        monkeypatch.setattr(
            "shutil.get_terminal_size", lambda fallback=None: os.terminal_size((40, 24))
        )
        b = box()
        lines, _, _ = b.render("word " * 200, 1000)
        assert "⋮" in lines[2]


class TestEditor:
    def editor(self, text="", cursor=None, **kwargs):
        b = box(**kwargs)
        e = LineEditor(b, history=History(path=None))
        e.text = text
        e.cursor = len(text) if cursor is None else cursor
        return e

    def type(self, editor, keys):
        for key in keys:
            editor.handle(key)
        return editor.text

    def test_typing_inserts(self):
        e = self.editor()
        assert self.type(e, "shalom") == "shalom"
        assert e.cursor == 6

    def test_typing_hebrew(self):
        e = self.editor()
        assert self.type(e, "שלום") == "שלום"

    def test_backspace(self):
        e = self.editor("shalom")
        e.handle("backspace")
        assert e.text == "shalo" and e.cursor == 5

    def test_backspace_at_the_start_does_nothing(self):
        e = self.editor("shalom", cursor=0)
        e.handle("backspace")
        assert e.text == "shalom"

    def test_backspace_reaches_into_the_prefill(self):
        """The old readline path could not: the prefill was part of the prompt."""
        b = box()
        e = LineEditor(b, prefill="q", history=History(path=None))
        e.handle("backspace")
        assert e.text == ""

    def test_delete_forward(self):
        e = self.editor("shalom", cursor=0)
        e.handle("delete")
        assert e.text == "halom"

    def test_insert_in_the_middle(self):
        e = self.editor("shlom", cursor=2)
        e.handle("a")
        assert e.text == "shalom" and e.cursor == 3

    def test_home_and_end(self):
        e = self.editor("shalom")
        e.handle("home")
        assert e.cursor == 0
        e.handle("end")
        assert e.cursor == 6

    def test_arrows(self):
        e = self.editor("shalom")
        e.handle("left")
        e.handle("left")
        assert e.cursor == 4
        e.handle("right")
        assert e.cursor == 5

    def test_arrows_stop_at_the_ends(self):
        e = self.editor("hi", cursor=0)
        e.handle("left")
        assert e.cursor == 0
        e.handle("end")
        e.handle("right")
        assert e.cursor == 2

    def test_word_motion(self):
        e = self.editor("Deuteronomy 11:26 please")
        e.handle("word-left")
        assert e.text[e.cursor:] == "please"
        e.handle("word-left")
        assert e.text[e.cursor:] == "11:26 please"
        e.handle("word-right")
        assert e.text[e.cursor:] == " please"

    def test_kill_to_end_and_yank(self):
        e = self.editor("shalom aleichem", cursor=7)
        e.handle("ctrl-k")
        assert e.text == "shalom "
        e.handle("ctrl-y")
        assert e.text == "shalom aleichem"

    def test_kill_to_start(self):
        e = self.editor("shalom aleichem", cursor=7)
        e.handle("ctrl-u")
        assert e.text == "aleichem" and e.cursor == 0

    def test_kill_word(self):
        e = self.editor("what is chesed")
        e.handle("ctrl-w")
        assert e.text == "what is "

    def test_control_aliases(self):
        e = self.editor("shalom")
        e.handle("ctrl-a")
        assert e.cursor == 0
        e.handle("ctrl-e")
        assert e.cursor == 6
        e.handle("ctrl-b")
        assert e.cursor == 5

    def test_enter_submits(self):
        assert self.editor("hi").handle("enter") == "submit"

    def test_alt_enter_inserts_a_newline(self):
        e = self.editor("first")
        e.handle("alt-enter")
        e.handle("x")
        assert e.text == "first\nx"

    def test_ctrl_c_cancels(self):
        assert self.editor("half a thought").handle("ctrl-c") == "cancel"

    def test_ctrl_d_on_an_empty_line_is_eof(self):
        assert self.editor("").handle("ctrl-d") == "eof"

    def test_ctrl_d_with_text_deletes_forward(self):
        e = self.editor("shalom", cursor=0)
        assert e.handle("ctrl-d") is None
        assert e.text == "halom"

    def test_paste_arrives_whole(self):
        e = self.editor()
        e.handle("paste:Deuteronomy 11:26-12:10")
        assert e.text == "Deuteronomy 11:26-12:10"

    def test_paste_keeps_its_line_breaks(self):
        e = self.editor()
        e.handle("paste:one\r\ntwo\rthree")
        assert e.text == "one\ntwo\nthree"

    def test_an_unknown_key_is_ignored(self):
        e = self.editor("shalom")
        assert e.handle("page-up") is None
        assert e.text == "shalom"

    def test_escape_does_not_insert_anything(self):
        e = self.editor("shalom")
        e.handle("escape")
        assert e.text == "shalom"


class TestHistoryKeys:
    def make(self, entries=()):
        h = History(path=None)
        h.entries = list(entries)
        e = LineEditor(box(), history=h)
        return e, h

    def test_up_recalls_the_last_question(self, terminal):
        e, _ = self.make(["what is chesed", "what is gevurah"])
        e.handle("up")
        assert e.text == "what is gevurah" and e.cursor == len(e.text)

    def test_up_twice_goes_further_back(self, terminal):
        e, _ = self.make(["what is chesed", "what is gevurah"])
        e.handle("up")
        e.handle("up")
        assert e.text == "what is chesed"

    def test_down_returns_to_the_draft(self, terminal):
        e, _ = self.make(["older"])
        e.text = "half typed"
        e.cursor = len(e.text)
        e.handle("up")
        assert e.text == "older"
        e.handle("down")
        assert e.text == "half typed"

    def test_up_moves_inside_a_wrapped_line_first(self, terminal):
        """History is only reachable from the first row, as in every shell."""
        e, _ = self.make(["older"])
        e.text = "d" * 200
        e.cursor = len(e.text)
        e.handle("up")
        assert e.text == "d" * 200
        assert e.cursor < 200

    def test_history_at_the_end_stops(self, terminal):
        e, _ = self.make(["only one"])
        e.handle("up")
        e.handle("up")
        assert e.text == "only one"


class TestHistoryFile:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "hist"
        h = History(path=path)
        h.add("what is chesed")
        h.add("what is gevurah")
        assert History(path=path).entries == ["what is chesed", "what is gevurah"]

    def test_blank_and_repeated_lines_are_dropped(self, tmp_path):
        h = History(path=tmp_path / "hist")
        h.add("same")
        h.add("same")
        h.add("   ")
        assert h.entries == ["same"]

    def test_a_multiline_question_stays_one_entry(self, tmp_path):
        path = tmp_path / "hist"
        h = History(path=path)
        h.add("first line\nsecond line")
        reloaded = History(path=path)
        assert reloaded.entries == ["first line\nsecond line"]

    def test_a_missing_file_is_not_an_error(self, tmp_path):
        assert History(path=tmp_path / "nope").entries == []

    def test_an_unwritable_path_is_not_an_error(self, tmp_path):
        h = History(path=tmp_path / "no-such-dir" / "hist")
        h.add("swallowed")  # must not raise


class TestEcho:
    def test_echo_carries_the_message(self):
        assert "shalom" in box().echo("shalom")

    def test_echo_is_marked(self):
        assert "›" in box().echo("shalom")

    def test_a_multiline_message_is_indented_under_the_marker(self):
        lines = box().echo("first\nsecond").split("\n")
        assert lines[0].endswith("first")
        assert lines[1] == "    second"


class TestErase:
    """Climbing back to the top of the block before clearing it."""

    def test_climbs_and_clears(self):
        assert PromptBox.erase_sequence(3) == "\033[3A\r\033[J"

    def test_zero_does_not_emit_a_bare_escape(self):
        """`\\033[0A` is a no-op on most terminals but not on all of them."""
        assert PromptBox.erase_sequence(0) == "\r\033[J"

    def test_the_readline_path_measures_wrapped_rows(self, terminal):
        b = box()
        assert b._rows_used("x" * 75) == 1  # 4 + 75 = 79, one short of wrapping
        assert b._rows_used("x" * 76) == 2
        assert b._rows_used("x" * 156) == 3

    def test_pending_is_empty_rather_than_raising_without_readline(self, monkeypatch):
        import builtins

        real = builtins.__import__

        def no_readline(name, *args, **kwargs):
            if name == "readline":
                raise ImportError("no readline here")
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_readline)
        assert PromptBox._pending() == ""


class TestKeyReading:
    """Byte sequences off the wire, named. Driven through a real pipe."""

    def send(self, data: bytes) -> str | None:
        read, write = os.pipe()
        os.write(write, data)
        os.close(write)
        try:
            return read_key(read, timeout=0.5)
        finally:
            os.close(read)

    @pytest.mark.parametrize("data,name", [
        (b"\r", "enter"),
        (b"\n", "alt-enter"),
        (b"\x7f", "backspace"),
        (b"\x08", "backspace"),
        (b"\x03", "ctrl-c"),
        (b"\x04", "ctrl-d"),
        (b"\x0b", "ctrl-k"),
        (b"\x1b[A", "up"),
        (b"\x1b[B", "down"),
        (b"\x1b[C", "right"),
        (b"\x1b[D", "left"),
        (b"\x1b[H", "home"),
        (b"\x1b[F", "end"),
        (b"\x1bOA", "up"),
        (b"\x1b[3~", "delete"),
        (b"\x1b[1~", "home"),
        (b"\x1b[1;5C", "word-right"),
        (b"\x1b[1;5D", "word-left"),
        (b"\x1bb", "alt-b"),
        (b"\x1bf", "alt-f"),
        (b"x", "x"),
    ])
    def test_named(self, data, name):
        assert self.send(data) == name

    def test_utf8_arrives_as_one_character(self):
        assert self.send("א".encode()) == "א"

    def test_bracketed_paste(self):
        assert self.send(b"\x1b[200~pasted text\x1b[201~") == "paste:pasted text"

    def test_nothing_to_read_returns_none(self):
        read, write = os.pipe()
        try:
            assert read_key(read, timeout=0.01) is None
        finally:
            os.close(read)
            os.close(write)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pty")
class TestInAPty:
    """The whole editor, in a real terminal, driven by keystrokes.

    This is the test the old box could not have passed: type past the right
    edge and assert that nothing was drawn outside it.
    """

    def run(self, keys: bytes, columns: int = 60):
        """Type `keys` into a box on a pty; return (submitted line, output)."""
        import pty
        import time

        pid, fd = pty.fork()
        if pid == 0:  # pragma: no cover — the child execs the editor
            try:
                # pty.fork gave the child real fds, but pytest's capture is
                # still sitting on sys.stdin/stdout; the editor asks those
                # objects whether they are a terminal.
                sys.stdin = os.fdopen(0, "r")
                sys.stdout = os.fdopen(1, "w")
                os.environ["COLUMNS"] = str(columns)
                import shutil as _shutil

                _shutil.get_terminal_size = lambda fallback=None: os.terminal_size(
                    (columns, 24)
                )
                b = PromptBox(
                    title="glm-5.2", hint="/help", badge="chat",
                    colour=False, max_width=columns, history=History(path=None),
                )
                line = b.ask()
                sys.stdout.write(f"\r\n<<{line}>>\r\n")
                sys.stdout.flush()
            except BaseException as exc:
                sys.stdout.write(f"\r\n<<ERROR {exc!r}>>\r\n")
                sys.stdout.flush()
            os._exit(0)

        time.sleep(0.3)  # let the child draw its first box
        os.write(fd, keys)
        out = b""
        deadline = time.time() + 5
        while time.time() < deadline:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
            if b">>" in out:
                break
        os.waitpid(pid, 0)
        text = out.decode(errors="replace")
        submitted = text.split("<<")[-1].split(">>")[0] if "<<" in text else None
        return submitted, text

    def test_a_typed_line_comes_back(self):
        line, _ = self.run(b"what is chesed\r")
        assert line == "what is chesed"

    def test_editing_keys_work_end_to_end(self):
        # "shalom" → home → "> " → end → backspace
        line, _ = self.run(b"shalom\x01> \x05\x7f\r")
        assert line == "> shalo"

    def test_a_long_line_never_draws_outside_the_box(self):
        """The bug: 200 characters used to run through the right border and
        land the wrap on top of the bottom one."""
        line, text = self.run(b"d" * 200 + b"\r", columns=60)
        assert line == "d" * 200
        drawn = [l for l in text.replace("\r", "\n").split("\n") if "│" in l]
        assert drawn, "the box was never drawn"
        for row in drawn:
            body = row.rstrip()
            assert visible_len(body) <= 60
            # Every text row is bordered on both sides — nothing escaped.
            assert body.startswith("│") and body.endswith("│")

    def test_the_box_is_gone_once_the_line_is_submitted(self):
        _, text = self.run(b"hi\r")
        after = text.split("<<")[0].split("\x1b[J")[-1]
        assert "╭" not in after and "╰" not in after

    def test_ctrl_c_raises_through(self):
        line, text = self.run(b"half a thought\x03")
        assert "KeyboardInterrupt" in text

    def test_ctrl_d_on_an_empty_box_is_eof(self):
        _, text = self.run(b"\x04")
        assert "EOFError" in text
