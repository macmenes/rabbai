"""The launch-screen quote.

Mostly guardrails on the collection itself: a quote that is too long to fit,
or attributed to nothing, is a bug that only shows up on someone's screen a
month later.
"""

from datetime import date, timedelta

import pytest

from rabbai import quotes
from rabbai.art import visible_len
from rabbai.bidi import has_rtl


class TestCollection:
    def test_there_are_enough_to_not_repeat_soon(self):
        assert len(quotes.QUOTES) >= 30

    def test_every_quote_has_english_and_a_source(self):
        for q in quotes.QUOTES:
            assert q.english.strip(), q
            assert q.source.strip(), q

    def test_no_duplicates(self):
        assert len(set(quotes.QUOTES)) == len(quotes.QUOTES)

    def test_hebrew_is_actually_hebrew(self):
        for q in quotes.QUOTES:
            if q.hebrew:
                assert has_rtl(q.hebrew), q.source

    @pytest.mark.parametrize("quote", quotes.QUOTES, ids=lambda q: q.source)
    def test_fits_in_two_lines_of_an_eighty_column_terminal(self, quote):
        """68 columns is the wrap limit the launch screen uses."""
        assert visible_len(quote.english) <= 2 * 68, "english is too long"
        assert visible_len(quote.hebrew) <= 68, "hebrew would wrap awkwardly"

    def test_english_has_no_stray_whitespace(self):
        for q in quotes.QUOTES:
            assert q.english == " ".join(q.english.split()), q.source


class TestDaily:
    def test_stable_within_a_day(self):
        day = date(2026, 8, 3)
        assert quotes.daily(day) == quotes.daily(day)

    def test_changes_the_next_day(self):
        day = date(2026, 8, 3)
        assert quotes.daily(day) != quotes.daily(day + timedelta(days=1))

    def test_walks_the_whole_collection_before_repeating(self):
        start = date(2026, 8, 3)
        run = [quotes.daily(start + timedelta(days=i)) for i in range(len(quotes.QUOTES))]
        assert len(set(run)) == len(quotes.QUOTES)

    def test_defaults_to_today(self):
        assert quotes.daily() == quotes.daily(date.today())


class TestRandom:
    def test_never_returns_the_excluded_one(self):
        current = quotes.QUOTES[0]
        for _ in range(200):
            assert quotes.random_quote(exclude=current) != current

    def test_returns_something_with_no_exclusion(self):
        assert quotes.random_quote() in quotes.QUOTES
