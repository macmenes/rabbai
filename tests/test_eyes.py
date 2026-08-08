"""The rabbi's eyes following the pointer.

Reading the mouse needs a real terminal, so what is tested here is everything
around that: which way the pupil should point, where the eyes are, when the
whole thing should be left switched off, and — most important — that the
escape sequences put the cursor back where they found it.
"""

import os

import pytest

from rabbai import art, eyes


class TestEyeCells:
    def test_finds_exactly_two_eyes(self):
        assert len(eyes.eye_cells(96)) == 2

    def test_both_eyes_are_on_the_same_row(self):
        rows = {r for r, _ in eyes.eye_cells(96)}
        assert len(rows) == 1

    def test_eyes_are_read_out_of_the_portrait_not_hardcoded(self):
        row = eyes.eye_cells(96)[0][0]
        assert art._PORTRAIT[row].count(".") == 2

    def test_the_mouth_is_not_mistaken_for_an_eye(self):
        """The mouth uses the same ink; the eyes are the topmost pair."""
        eye_row = eyes.eye_cells(96)[0][0]
        lower = [i for i, r in enumerate(art._PORTRAIT) if "." in r and i > eye_row]
        assert lower, "no mouth in the grid — this test is watching nothing"

    def test_columns_shift_with_the_terminal_width(self):
        narrow = [c for _, c in eyes.eye_cells(60)]
        wide = [c for _, c in eyes.eye_cells(100)]
        assert all(w > n for w, n in zip(wide, narrow))

    def test_eyes_are_symmetric_about_the_face(self):
        (_, left), (_, right) = eyes.eye_cells(96)
        span = max(len(r.rstrip()) for r in art._PORTRAIT)
        pad = (96 - span) // 2
        assert (left - pad) + (right - pad) == span - 1


class TestDirection:
    """(dx, dy) with y positive downwards, each component in -1..1."""

    def test_looks_left(self):
        assert eyes.direction(50, 10, 5, 10) == (-1, 0)

    def test_looks_right(self):
        assert eyes.direction(50, 10, 95, 10) == (1, 0)

    def test_looks_up(self):
        assert eyes.direction(50, 20, 50, 2) == (0, -1)

    def test_looks_down(self):
        assert eyes.direction(50, 5, 50, 30) == (0, 1)

    def test_looks_diagonally(self):
        assert eyes.direction(50, 20, 90, 2) == (1, -1)
        assert eyes.direction(50, 2, 10, 30) == (-1, 1)

    def test_dead_ahead_is_centre(self):
        assert eyes.direction(50, 10, 50, 10) == (0, 0)

    def test_rows_count_double_for_the_cell_aspect_ratio(self):
        """A cell is about twice as tall as it is wide, so five rows up is
        further than five columns across and the gaze should favour vertical."""
        assert eyes.direction(50, 20, 55, 15)[1] == -1

    def test_every_direction_is_reachable(self):
        seen = {
            eyes.direction(50, 20, col, row)
            for col in range(1, 100, 3)
            for row in range(1, 45, 2)
        }
        assert seen == set(eyes.PUPILS)

    def test_components_are_always_in_range(self):
        for col in range(1, 200, 7):
            for row in range(1, 60, 3):
                dx, dy = eyes.direction(50, 20, col, row)
                assert dx in (-1, 0, 1) and dy in (-1, 0, 1)


class TestPupil:
    def test_there_is_a_glyph_for_all_nine_directions(self):
        assert len(eyes.PUPILS) == 9
        assert len(set(eyes.PUPILS.values())) == 9

    def test_centre_is_a_full_cell(self):
        assert eyes.PUPILS[(0, 0)] == "█"

    def test_each_glyph_is_a_single_cell(self):
        for glyph in eyes.PUPILS.values():
            assert art.visible_len(glyph) == 1

    def test_colour_inks_pupil_on_sclera(self):
        out = eyes.pupil(0, 0)
        assert f"38;5;{eyes.PUPIL_INK}" in out and f"48;5;{eyes.SCLERA_INK}" in out
        assert art.visible_len(out) == 1

    def test_plain_mode_is_the_bare_glyph(self):
        assert eyes.pupil(-1, -1, colour=False) == "▘"

    def test_an_unknown_direction_falls_back_to_centre(self):
        assert eyes.pupil(9, 9, colour=False) == "█"


class TestPaint:
    """The repaint must leave the cursor exactly where it found it — the
    prompt is drawn from there a moment later."""

    def test_saves_and_restores_the_cursor(self):
        seq = eyes.paint(eyes.eye_cells(96), up=14, dx=0, dy=0)
        assert seq.startswith("\033[s")
        assert seq.endswith("\033[u")

    def test_every_save_is_matched_by_a_restore(self):
        seq = eyes.paint(eyes.eye_cells(96), up=14, dx=1, dy=1)
        assert seq.count("\033[s") == seq.count("\033[u")

    def test_paints_one_glyph_per_eye(self):
        cells = eyes.eye_cells(96)
        seq = eyes.paint(cells, up=14, dx=-1, dy=0)
        assert seq.count(eyes.PUPILS[(-1, 0)]) == len(cells)

    def test_moves_up_to_reach_the_banner(self):
        assert "\033[14A" in eyes.paint(eyes.eye_cells(96), up=14, dx=0, dy=0)


class TestEnabled:
    @pytest.fixture(autouse=True)
    def tty(self, monkeypatch):
        class Fake:
            def isatty(self):
                return True
        monkeypatch.setattr("sys.stdin", Fake())
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("RABBAI_EYES", raising=False)
        return Fake()

    def test_on_for_a_known_terminal(self, monkeypatch, tty):
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        assert eyes.enabled(tty)

    def test_off_for_an_unknown_terminal(self, monkeypatch, tty):
        monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
        assert not eyes.enabled(tty)

    def test_env_var_forces_it_on(self, monkeypatch, tty):
        monkeypatch.setenv("TERM_PROGRAM", "Apple_Terminal")
        monkeypatch.setenv("RABBAI_EYES", "1")
        assert eyes.enabled(tty)

    def test_env_var_forces_it_off(self, monkeypatch, tty):
        """The escape hatch, for a terminal that claims support and mishandles it."""
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        monkeypatch.setenv("RABBAI_EYES", "0")
        assert not eyes.enabled(tty)

    def test_no_color_switches_it_off(self, monkeypatch, tty):
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        monkeypatch.setenv("NO_COLOR", "1")
        assert not eyes.enabled(tty)

    def test_off_when_piped(self, monkeypatch):
        class NotTty:
            def isatty(self):
                return False
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        assert not eyes.enabled(NotTty())

    def test_off_when_stdin_is_not_a_tty(self, monkeypatch):
        """Mouse reports arrive on stdin; without one there is nothing to read."""
        class Out:
            def isatty(self):
                return True
        class NoIn:
            def isatty(self):
                return False
        monkeypatch.setenv("TERM_PROGRAM", "ghostty")
        monkeypatch.setattr("sys.stdin", NoIn())
        assert not eyes.enabled(Out())


class TestWatchGuards:
    def test_returns_nothing_without_an_anchor(self, monkeypatch):
        """No anchor means the banner's position is unknown — do not guess."""
        monkeypatch.setattr(eyes, "enabled", lambda stream=None: True)
        assert eyes.watch(96, eye_row=None) == ""

    def test_disabled_terminal_returns_nothing(self, monkeypatch):
        monkeypatch.setattr(eyes, "enabled", lambda stream=None: False)
        assert eyes.watch(96, eye_row=5) == ""


class TestTrackingSequences:
    def test_every_mode_turned_on_is_turned_off(self):
        for mode in ("1003", "1006"):
            assert f"?{mode}h" in eyes.TRACK_ON
            assert f"?{mode}l" in eyes.TRACK_OFF

    def test_any_event_tracking_is_requested(self):
        """1002 only reports while dragging; the eyes must follow a bare move."""
        assert "?1003h" in eyes.TRACK_ON

    def test_sgr_coordinates_are_requested(self):
        """The default encoding cannot express a column past 223."""
        assert "?1006h" in eyes.TRACK_ON

    def test_the_mouse_pattern_parses_a_real_report(self):
        m = eyes._MOUSE_RE.search(b"\033[<35;42;9M")
        assert m and (int(m.group(2)), int(m.group(3))) == (42, 9)

    def test_the_mouse_pattern_ignores_unrelated_escapes(self):
        assert not eyes._MOUSE_RE.search(b"\033[2J\033[H")


class TestCentreDeadzone:
    def test_hovering_on_the_face_is_met_with_a_straight_look(self):
        for col in (48, 50, 52):
            for row in (9, 10, 11):
                assert eyes.direction(50, 10, col, row) == (0, 0)

    def test_just_outside_the_deadzone_the_pupil_moves(self):
        assert eyes.direction(50, 10, 50 + eyes.CENTRE_RADIUS + 2, 10) == (1, 0)

    def test_the_deadzone_is_small_enough_to_stay_expressive(self):
        assert 1 <= eyes.CENTRE_RADIUS <= 5
