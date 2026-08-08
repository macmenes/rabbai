"""Launch-screen art.

The portrait is data, so the tests are about the invariants that keep it
looking right — a symmetric grid, uniform row lengths, a palette that covers
every glyph used — rather than about the pixels themselves.
"""

import re

import pytest

from rabbai import art

ANSI = re.compile(r"\033\[[0-9;]*m")


class TestGrid:
    def test_rows_are_all_the_same_width(self):
        widths = {len(row) for row in art._PORTRAIT}
        assert len(widths) == 1, f"ragged grid: {sorted(widths)}"

    def test_grid_is_left_right_symmetric(self):
        for i, row in enumerate(art._PORTRAIT):
            assert row == row[::-1], f"row {i} is lopsided: {row!r}"

    def test_every_glyph_has_a_colour_and_a_plain_form(self):
        used = {ch for row in art._PORTRAIT for ch in row} - {" "}
        assert used <= set(art._INK), f"no colour for {used - set(art._INK)}"
        assert used <= set(art._PLAIN), f"no plain form for {used - set(art._PLAIN)}"

    def test_wordmark_rows_are_the_same_width(self):
        assert len({len(row) for row in art._WORDMARK}) == 1


class TestVisibleLen:
    def test_plain_ascii_is_its_length(self):
        assert art.visible_len("shalom") == 6

    def test_escape_sequences_take_no_space(self):
        assert art.visible_len("\033[38;5;31mshalom\033[0m") == 6

    def test_nikkud_do_not_count(self):
        """The whole reason this is not `len`."""
        bare = "אל תסתכל"
        pointed = "אַל תִּסְתַּכֵּל"
        assert art.visible_len(bare) == len(bare)
        assert art.visible_len(pointed) == art.visible_len(bare)

    def test_empty(self):
        assert art.visible_len("") == 0


class TestRendering:
    def test_colour_rows_carry_escapes_and_plain_rows_do_not(self):
        assert "\033[" in "".join(art.portrait(colour=True))
        assert "\033[" not in "".join(art.portrait(colour=False))

    def test_rendered_rows_are_as_wide_as_the_grid_says(self):
        for cells, rendered in zip(art._PORTRAIT, art.portrait(colour=True)):
            assert art.visible_len(rendered) == len(cells.rstrip())

    def test_colour_and_plain_have_the_same_shape(self):
        for lit, plain in zip(art.portrait(colour=True), art.portrait(colour=False)):
            assert art.visible_len(lit) == art.visible_len(plain)

    def test_no_row_is_wider_than_the_grid(self):
        span = len(art._PORTRAIT[0])
        assert all(art.visible_len(r) <= span for r in art.portrait(colour=True))


class TestBanner:
    @pytest.mark.parametrize("width", [40, 60, 80, 96, 120])
    def test_never_overflows_the_terminal(self, width):
        for line in art.banner(width=width, colour=True).split("\n"):
            assert art.visible_len(line) <= width, f"{width}: {line!r}"

    def test_art_stays_aligned_to_itself(self):
        """The drawing is centred as one block, not row by row.

        Centring each row on its own width would shear the portrait: a narrow
        row like the crown would slide right relative to the brim under it. So
        the offset between a row's indent on screen and its indent in the grid
        has to be the same number for every row.
        """
        rows = art.banner(width=90, colour=False).split("\n")[1:1 + len(art._PORTRAIT)]
        offsets = {
            (len(drawn) - len(drawn.lstrip())) - (len(cells) - len(cells.lstrip()))
            for cells, drawn in zip(art._PORTRAIT, rows)
        }
        assert len(offsets) == 1, f"sheared: offsets {sorted(offsets)}"

    def test_contains_the_wordmark_and_subtitle(self):
        text = ANSI.sub("", art.banner(width=96, colour=True))
        assert art.SUBTITLE in text
        assert art._WORDMARK[0] in text

    def test_plain_banner_has_no_escapes(self):
        assert "\033[" not in art.banner(width=80, colour=False)


class TestCentre:
    def test_centres_on_visible_width_not_byte_length(self):
        plain = art.centre("abcd", 20)
        lit = art.centre("\033[1mabcd\033[0m", 20)
        assert len(plain) - len(plain.lstrip()) == len(lit) - len(lit.lstrip())

    def test_too_wide_is_not_negatively_padded(self):
        assert art.centre("x" * 40, 10) == "x" * 40
