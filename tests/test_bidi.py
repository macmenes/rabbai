"""Bidi reordering tests.

Expected values are written as explicit slices of the input rather than as
literal reversed strings — a reversed Hebrew literal in source is unreadable
and impossible to review.
"""

import pytest

from rabbai.bidi import (
    for_terminal,
    for_terminal_styled,
    has_rtl,
    terminal_needs_reordering,
    to_display,
)

SHALOM = "שלום"
MODEH = "מודה"
ANI = "אני"


class TestDetection:
    def test_has_rtl_finds_hebrew(self):
        assert has_rtl(SHALOM)
        assert has_rtl(f"say {SHALOM}")

    def test_has_rtl_false_for_latin(self):
        assert not has_rtl("hello world")
        assert not has_rtl("")

    def test_niqqud_counts_as_rtl(self):
        assert has_rtl("בָּרוּךְ")


class TestReordering:
    def test_single_word_reverses(self):
        assert to_display(SHALOM) == SHALOM[::-1]

    def test_word_order_reverses_too(self):
        """The whole run flips, so the first word ends up rightmost."""
        assert to_display(f"{MODEH} {ANI}") == f"{ANI[::-1]} {MODEH[::-1]}"

    def test_latin_is_left_alone(self):
        assert to_display("hello world") == "hello world"

    def test_empty_string(self):
        assert to_display("") == ""

    def test_hebrew_run_reverses_inside_latin(self):
        assert to_display(f"say {SHALOM} now") == f"say {SHALOM[::-1]} now"

    def test_latin_run_keeps_its_order_inside_hebrew(self):
        out = to_display(f"{MODEH} hello {ANI}")
        assert "hello" in out, "Latin must not be reversed"

    def test_digits_stay_left_to_right_in_hebrew(self):
        """A number reads the same in both directions — 19 must not become 91."""
        out = to_display(f"{MODEH} 19")
        assert "19" in out
        assert "91" not in out

    def test_brackets_are_mirrored(self):
        out = to_display(f"({SHALOM})")
        # The run reverses, so the opening paren must flip to stay opening.
        assert out.startswith("(") and out.endswith(")")

    def test_applying_twice_restores_the_original(self):
        """Guards the 'apply exactly once, at write time' contract."""
        text = f"{MODEH} {ANI}"
        assert to_display(to_display(text)) == text

    def test_embedded_numbers_do_not_round_trip(self):
        """Not a defect — numbers sit a level deeper, so the transform is not
        an involution once one is present. Pinned so it is not 'fixed'.

        Reading the display right-to-left still gives the right result: the
        Hebrew word sits rightmost with the number to its left.
        """
        text = f"{MODEH} 19"
        display = to_display(text)
        assert display == f"19 {MODEH[::-1]}"
        assert to_display(display) != text

    def test_multiword_phrase_roundtrips_by_reversal(self):
        text = f"{MODEH} {ANI} {SHALOM}"
        assert to_display(text) == text[::-1]

    def test_trailing_punctuation_after_hebrew(self):
        out = to_display(f"{SHALOM}.")
        # The period is neutral with Latin base direction, so it stays trailing.
        assert out.endswith(".")

    def test_newlines_are_not_handled_here(self):
        """to_display works on one line; for_terminal splits."""
        assert "\n" in to_display(f"{SHALOM}\n{SHALOM}")


class TestTerminalGating:
    def test_env_override_forces_on(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        assert terminal_needs_reordering()

    def test_env_override_forces_off(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "0")
        assert not terminal_needs_reordering()

    def test_non_tty_is_left_in_logical_order(self, monkeypatch):
        """Piped output must stay logical so it pastes and greps correctly."""
        monkeypatch.delenv("RABBAI_BIDI", raising=False)

        class NotATty:
            def isatty(self):
                return False

        assert not terminal_needs_reordering(NotATty())

    def test_native_bidi_terminal_is_skipped(self, monkeypatch):
        monkeypatch.delenv("RABBAI_BIDI", raising=False)
        monkeypatch.setenv("TERM_PROGRAM", "mlterm")

        class Tty:
            def isatty(self):
                return True

        assert not terminal_needs_reordering(Tty())

    def test_ghostty_needs_reordering(self, monkeypatch):
        monkeypatch.delenv("RABBAI_BIDI", raising=False)
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        monkeypatch.setenv("TERM", "xterm-256color")

        class Tty:
            def isatty(self):
                return True

        assert terminal_needs_reordering(Tty())


class TestForTerminal:
    def test_passthrough_when_disabled(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "0")
        assert for_terminal(SHALOM) == SHALOM

    def test_reorders_when_enabled(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        assert for_terminal(SHALOM) == SHALOM[::-1]

    def test_each_line_reordered_independently(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        out = for_terminal(f"{SHALOM}\n{MODEH}")
        assert out == f"{SHALOM[::-1]}\n{MODEH[::-1]}"

    def test_latin_untouched_even_when_enabled(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        assert for_terminal("plain text") == "plain text"


class TestForTerminalStyled:
    """Reordering a line that already carries ANSI colour.

    The regression this covers: `for_terminal` was being handed the coloured
    line, so it reversed the escape sequences along with the text and the
    launch screen printed `Re'eh 0]ארm` where the parsha name should have been.
    """

    AMBER = "\033[38;5;137m"
    RESET = "\033[0m"

    def test_escape_sequences_survive_intact(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        out = for_terminal_styled(f"{self.AMBER}{SHALOM}{self.RESET}")
        assert out.startswith(self.AMBER)
        assert out.endswith(self.RESET)

    def test_the_text_between_them_is_still_reordered(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        out = for_terminal_styled(f"{self.AMBER}{SHALOM}{self.RESET}")
        assert out == f"{self.AMBER}{SHALOM[::-1]}{self.RESET}"

    def test_a_mixed_line_keeps_the_latin_in_place(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        line = f"This week: \033[1mRe'eh\033[0m {self.AMBER}{SHALOM}{self.RESET}"
        out = for_terminal_styled(line)
        assert "This week: " in out
        assert "Re'eh" in out
        assert SHALOM[::-1] in out

    def test_no_bracket_from_an_escape_is_ever_mirrored(self, monkeypatch):
        """`[` inside an escape must not be flipped to `]` by the mirror rule."""
        monkeypatch.setenv("RABBAI_BIDI", "1")
        out = for_terminal_styled(f"{self.AMBER}{SHALOM}{self.RESET}")
        assert "]" not in out

    def test_passthrough_when_disabled(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "0")
        line = f"{self.AMBER}{SHALOM}{self.RESET}"
        assert for_terminal_styled(line) == line

    def test_latin_only_is_returned_untouched(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        line = f"{self.AMBER}plain{self.RESET}"
        assert for_terminal_styled(line) == line

    def test_cursor_movement_escapes_are_left_alone(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        out = for_terminal_styled(f"\033[2A\033[K{SHALOM}")
        assert out == f"\033[2A\033[K{SHALOM[::-1]}"

    def test_matches_for_terminal_when_there_is_no_colour(self, monkeypatch):
        monkeypatch.setenv("RABBAI_BIDI", "1")
        assert for_terminal_styled(SHALOM) == for_terminal(SHALOM)
