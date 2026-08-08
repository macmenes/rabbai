"""The one-line thinking display.

Two things matter and both are testable without a terminal: the text picked
out of the reasoning (a gist while it runs, a résumé when it ends), and the
escape sequences written to the stream — because the whole point is that the
thinking occupies exactly one line and then stops existing.
"""

import io

import pytest

from rabbai.art import visible_len
from rabbai.thinking import Thinking, fragments, gist, resume, truncate


class Clock:
    """A hand-wound monotonic clock, so elapsed seconds are assertable."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def tick(self, seconds):
        self.now += seconds


def make(mode="line", width=80, colour=False):
    clock = Clock()
    stream = io.StringIO()
    t = Thinking(mode, colour=colour, width=width, stream=stream, clock=clock)
    return t, stream, clock


class TestFragments:
    def test_splits_on_sentences(self):
        assert fragments("First thought. Second thought.") == [
            "First thought.", "Second thought."
        ]

    def test_splits_on_newlines_and_bullets(self):
        parts = fragments("Plan:\n- check Rashi\n- then the Rambam")
        assert parts == ["Plan:", "check Rashi", "then the Rambam"]

    def test_strips_markdown_scaffolding(self):
        assert fragments("**Identify** the `core` question") == [
            "Identify the core question"
        ]

    def test_empty_text_is_no_fragments(self):
        assert fragments("") == [] and fragments("   \n  ") == []


class TestGist:
    def test_shows_the_latest_thought_not_the_first(self):
        """The first line of reasoning is always the question restated."""
        text = "The user is asking about chesed. So the Rambam's view is what matters."
        assert gist(text, 80) == "So the Rambam's view is what matters."

    def test_a_stub_is_joined_to_the_thought_before_it(self):
        text = "The Alter Rebbe reads this as bittul. So:"
        assert gist(text, 80) == "The Alter Rebbe reads this as bittul. So:"

    def test_fits_the_limit(self):
        text = "x" * 200
        assert visible_len(gist(text, 40)) <= 40

    def test_nothing_yet_is_empty(self):
        assert gist("", 40) == ""


class TestResume:
    def test_takes_the_conclusion_from_the_end(self):
        text = (
            "First I restate the question. Then I consider Rashi. "
            "The answer is that both readings hold."
        )
        assert "both readings hold" in " ".join(resume(text, 60))

    def test_never_exceeds_two_lines(self):
        text = ". ".join(f"thought number {i}" for i in range(50))
        assert len(resume(text, 40)) <= 2

    def test_lines_fit_the_limit(self):
        text = ". ".join(f"a somewhat longer thought number {i}" for i in range(20))
        assert all(visible_len(line) <= 40 for line in resume(text, 40))

    def test_a_row_budget_of_one_is_honoured(self):
        text = ". ".join(f"thought number {i}" for i in range(20))
        assert len(resume(text, 40, rows=1)) == 1

    def test_an_overlong_tail_ends_in_an_ellipsis(self):
        assert resume("word " * 200, 30)[-1].endswith("…")

    def test_no_reasoning_is_no_lines(self):
        assert resume("", 40) == []


class TestTruncate:
    def test_short_text_is_untouched(self):
        assert truncate("shalom", 40) == "shalom"

    def test_long_text_ends_in_an_ellipsis(self):
        out = truncate("x" * 50, 10)
        assert out.endswith("…") and visible_len(out) <= 10

    def test_hebrew_is_measured_in_columns(self):
        """Nikkud are combining marks: counting them would cut the line in half."""
        pointed = "אָנָּא בְּכֹחַ גְּדֻלַּת יְמִינְךָ"
        assert visible_len(pointed) < len(pointed)
        assert truncate(pointed, visible_len(pointed)) == pointed

    def test_zero_limit_is_empty(self):
        assert truncate("anything", 0) == ""


class TestLiveLine:
    def test_every_frame_rewrites_the_same_line(self):
        t, stream, clock = make()
        t.feed("Thinking about the Rambam. ")
        clock.tick(2)
        t.feed("Now about the Alter Rebbe.")
        out = stream.getvalue()
        # One line, erased and redrawn — never advanced.
        assert "\n" not in out
        assert out.count("\r\033[K") == 2

    def test_the_line_fits_the_terminal(self):
        t, stream, _ = make(width=60)
        t.feed("A very long thought. " * 40)
        drawn = stream.getvalue().split("\r\033[K")[-1]
        assert visible_len(drawn) <= 60

    def test_it_shows_the_seconds(self):
        t, stream, clock = make()
        t.feed("start")
        clock.tick(7)
        t.feed(" more")
        assert "7s" in stream.getvalue()

    def test_off_mode_shows_no_reasoning_text(self):
        t, stream, _ = make("off")
        t.feed("the secret internal monologue")
        assert "secret" not in stream.getvalue()
        assert "thinking" in stream.getvalue()

    def test_full_mode_prints_the_tokens(self):
        t, stream, _ = make("full")
        t.feed("the whole monologue")
        assert "the whole monologue" in stream.getvalue()

    def test_an_unknown_mode_falls_back_to_one_line(self):
        assert Thinking("nonsense").mode == "line"


class TestClose:
    def test_the_live_line_is_erased_and_a_resume_left(self):
        t, stream, clock = make()
        t.feed("Restating the question. The conclusion is that both hold.")
        clock.tick(9)
        lines = t.close()
        out = stream.getvalue()
        assert out.endswith("\n\n")
        assert "thought for 9s" in out
        assert "both hold" in out
        assert lines and all("\n" not in line for line in lines)

    def test_closing_twice_writes_nothing_more(self):
        t, stream, _ = make()
        t.feed("something")
        t.close()
        before = stream.getvalue()
        t.close()
        assert stream.getvalue() == before

    def test_closing_without_any_thinking_is_silent(self):
        t, stream, _ = make()
        assert t.close() == []
        assert stream.getvalue() == ""

    def test_off_mode_keeps_only_the_duration(self):
        t, stream, clock = make("off")
        t.feed("the secret internal monologue")
        clock.tick(4)
        t.close()
        assert "thought for 4s" in stream.getvalue()
        assert "secret" not in stream.getvalue()

    def test_abandon_leaves_nothing_behind(self):
        t, stream, clock = make()
        t.feed("half a thought that led nowhere")
        clock.tick(3)
        t.abandon()
        out = stream.getvalue()
        assert out.endswith("\r\033[K")
        assert "thought for" not in out

    def test_abandon_after_close_is_a_no_op(self):
        t, stream, _ = make()
        t.feed("x")
        t.close()
        before = stream.getvalue()
        t.abandon()
        assert stream.getvalue() == before

    def test_active_tracks_the_lifecycle(self):
        t, _, _ = make()
        assert not t.active
        t.feed("thinking")
        assert t.active
        t.close()
        assert not t.active

    @pytest.mark.parametrize("mode", ["line", "off", "full"])
    def test_the_summary_never_wraps_the_terminal(self, mode):
        t, _, clock = make(mode, width=64)
        t.feed("A long-winded conclusion about the Rambam and the Alter Rebbe. " * 6)
        clock.tick(11)
        assert all(visible_len(line) <= 64 for line in t.summary())


class TestColour:
    def test_colour_off_emits_no_escapes_but_the_erase(self):
        t, stream, _ = make(colour=False)
        t.feed("plain")
        t.close()
        assert "\033[2m" not in stream.getvalue()

    def test_colour_on_dims_the_line(self):
        t, stream, _ = make(colour=True)
        t.feed("lit")
        assert "\033[2m" in stream.getvalue()


class TestToolRounds:
    """A round that ended in a tool call keeps only its duration.

    The "⟢ searched: …" line printed underneath already says what the thinking
    resolved to do; the résumé would say it a second time, in worse prose.
    """

    def test_no_resume_when_not_summarising(self):
        t, stream, clock = make()
        t.feed("I should look this up. Let me search Sefaria for it.")
        clock.tick(3)
        t.close(summarise=False)
        # What survives the final erase is all that stays on screen.
        kept = stream.getvalue().split("\r\033[K")[-1]
        assert "thought for 3s" in kept
        assert "search" not in kept

    def test_it_sits_directly_on_the_tool_line(self):
        t, stream, _ = make()
        t.feed("looking it up")
        t.close(summarise=False)
        assert stream.getvalue().endswith("\n")
        assert not stream.getvalue().endswith("\n\n")

    def test_a_resume_keeps_its_blank_line(self):
        t, stream, _ = make()
        t.feed("and so the answer is both.")
        t.close()
        assert stream.getvalue().endswith("\n\n")
