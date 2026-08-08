"""The tools the rabbi can call.

Sefaria is stubbed throughout — these test the layer that decides *what* to
ask and how to report it, which is where every bug so far has lived.
"""

import pytest

from rabbai import tools
from rabbai.sefaria import Passage, SefariaError


class FakeSefaria:
    def __init__(self, hits=None, passage=None, fail=False):
        self._hits = hits if hits is not None else []
        self._passage = passage
        self.fail = fail
        self.queries = []

    def search(self, query, limit=12):
        self.queries.append(query)
        if self.fail:
            raise SefariaError("offline")
        # Long phrases match nothing, the way the real index behaves.
        if len(query.split()) > 3:
            return []
        return self._hits

    def text(self, ref):
        if self.fail:
            raise SefariaError("offline")
        return self._passage or Passage(ref=ref)

    def rashi_on(self, ref):
        return Passage(ref=f"Rashi on {ref}", english=["Rashi says a thing."])


HIT = {
    "ref": "Siddur Edot HaMizrach, Weekday Shacharit, Incense Offering 10",
    "work": "Siddur Edot HaMizrach",
    "text": "אָנָּא בְּכֹחַ. גְּדוּלַת יְמִינֶךָ. תַּתִּיר צְרוּרָה:",
    "version": "",
}


class TestResolveQuery:
    """Transliterated names become Hebrew before the query is sent.

    This is the fix for the model being unable to type Hebrew: asked to search
    Ana BeKoach it emitted `אנא בכח גדלת ימינך תיר`, with letters missing.
    """

    @pytest.mark.parametrize("name", [
        "Ana BeKoach", "ana bekoach", "Ana B'Koach", "ana-bekoach", "the Ana BeKoach",
    ])
    def test_prayer_names_resolve_however_transliterated(self, name):
        query, note = tools.resolve_query(name)
        assert query == "אנא בכח גדולת ימינך"
        assert note

    def test_hebrew_is_passed_through_untouched(self):
        hebrew = "שמע ישראל"
        assert tools.resolve_query(hebrew) == (hebrew, "")

    def test_unknown_query_is_left_alone(self):
        assert tools.resolve_query("what is repentance") == ("what is repentance", "")

    def test_trailing_punctuation_does_not_defeat_the_lookup(self):
        assert tools.resolve_query("Modeh Ani?")[0].startswith("מודה אני")

    def test_every_incipit_is_hebrew(self):
        for name, incipit in tools.PRAYER_INCIPITS.items():
            assert any("֐" <= c <= "׿" for c in incipit), name


class TestSearchTorah:
    def test_returns_the_vocalized_text(self):
        fake = FakeSefaria(hits=[HIT])
        out = tools.run("search_torah", {"query": "Ana BeKoach"}, texts=fake)
        assert "אָנָּא בְּכֹחַ" in out.text
        assert HIT["ref"] in out.text

    def test_searches_the_resolved_hebrew_not_the_english(self):
        fake = FakeSefaria(hits=[HIT])
        tools.run("search_torah", {"query": "Ana BeKoach"}, texts=fake)
        assert fake.queries[0] == "אנא בכח גדולת ימינך"

    def test_result_tells_the_model_not_to_search_again(self):
        """Left unsaid, the model treated a good hit as a lead and re-searched."""
        fake = FakeSefaria(hits=[HIT])
        out = tools.run("search_torah", {"query": "Ana BeKoach"}, texts=fake)
        assert "do not search again" in out.text.lower()

    def test_a_long_phrase_is_retried_with_fewer_words(self):
        fake = FakeSefaria(hits=[HIT])
        long_q = "אנא בכח גדולת ימינך תתיר צרורה קבל נא"
        out = tools.run("search_torah", {"query": long_q}, texts=fake)
        assert len(fake.queries) == 2
        assert len(fake.queries[1].split()) == 3
        assert "אָנָּא בְּכֹחַ" in out.text

    def test_no_results_steers_away_from_retyping_hebrew(self):
        fake = FakeSefaria(hits=[])
        out = tools.run("search_torah", {"query": "nothing here at all"}, texts=fake)
        assert "do not retype the hebrew" in out.text.lower()

    def test_duplicate_refs_are_collapsed(self):
        fake = FakeSefaria(hits=[HIT, dict(HIT), dict(HIT, ref="Other 1:1")])
        out = tools.run("search_torah", {"query": "Ana BeKoach"}, texts=fake)
        assert out.text.count(HIT["ref"]) == 1

    def test_limit_is_clamped(self):
        fake = FakeSefaria(hits=[HIT])
        tools.run("search_torah", {"query": "shema", "limit": 500}, texts=fake)
        tools.run("search_torah", {"query": "shema", "limit": 0}, texts=fake)

    def test_empty_query(self):
        out = tools.run("search_torah", {}, texts=FakeSefaria())
        assert "no query" in out.text.lower()

    def test_a_sefaria_outage_is_reported_not_raised(self):
        out = tools.run("search_torah", {"query": "shema"}, texts=FakeSefaria(fail=True))
        assert "failed" in out.text.lower()

    def test_oversized_results_are_truncated(self):
        big = dict(HIT, text="א" * 20000)
        out = tools.run("search_torah", {"query": "shema"}, texts=FakeSefaria(hits=[big]))
        assert len(out.text) <= tools.MAX_RESULT_CHARS + 40


class TestReadText:
    def test_reads_a_reference(self):
        p = Passage(ref="Pirkei Avot 4:1", hebrew=["אֵיזֶהוּ חָכָם"], english=["Who is wise"])
        out = tools.run("read_text", {"ref": "Pirkei Avot 4:1"}, texts=FakeSefaria(passage=p))
        assert "אֵיזֶהוּ חָכָם" in out.text

    def test_rashi_is_opt_in(self):
        p = Passage(ref="Genesis 1:1", hebrew=["בְּרֵאשִׁית"], english=["In the beginning"])
        fake = FakeSefaria(passage=p)
        without = tools.run("read_text", {"ref": "Genesis 1:1"}, texts=fake)
        with_r = tools.run("read_text", {"ref": "Genesis 1:1", "with_rashi": True}, texts=fake)
        assert "Rashi" not in without.text
        assert "Rashi" in with_r.text

    def test_an_empty_ref_points_back_at_search(self):
        out = tools.run("read_text", {"ref": "Nowhere 9:9"}, texts=FakeSefaria())
        assert "search_torah" in out.text

    def test_missing_ref(self):
        out = tools.run("read_text", {}, texts=FakeSefaria())
        assert "no reference" in out.text.lower()


class TestSiddurPage:
    def test_known_prayer_returns_its_page(self):
        """42 per the siddur's own table of contents. It said 79 until the
        index was rebuilt from the scanned contents pages; 79 is Kaddish
        D'Rabbanan."""
        out = tools.run("siddur_page", {"prayer": "shema"}, texts=FakeSefaria())
        assert "page 42" in out.text

    def test_ana_bekoach_is_indexed(self):
        """Confirmed against the printed page during this investigation."""
        out = tools.run("siddur_page", {"prayer": "ana bekoach"}, texts=FakeSefaria())
        assert "22" in out.text

    def test_it_says_plainly_that_it_cannot_see_the_page(self):
        out = tools.run("siddur_page", {"prayer": "shema"}, texts=FakeSefaria())
        assert "cannot see" in out.text.lower()

    def test_unknown_prayer_does_not_invent_a_page(self):
        out = tools.run("siddur_page", {"prayer": "zzzz nonsense"}, texts=FakeSefaria())
        assert "not indexed" in out.note


class TestRun:
    def test_arguments_arrive_as_a_json_string(self):
        fake = FakeSefaria(hits=[HIT])
        out = tools.run("search_torah", '{"query": "Ana BeKoach"}', texts=fake)
        assert HIT["ref"] in out.text

    def test_malformed_json_is_reported_not_raised(self):
        out = tools.run("search_torah", "{not json", texts=FakeSefaria())
        assert "could not parse" in out.text.lower()

    def test_empty_arguments_string(self):
        out = tools.run("search_torah", "", texts=FakeSefaria())
        assert "no query" in out.text.lower()

    def test_unknown_tool_name(self):
        out = tools.run("fly_to_the_moon", {}, texts=FakeSefaria())
        assert "no such tool" in out.text.lower()

    def test_a_crashing_tool_cannot_kill_the_turn(self, monkeypatch):
        def boom(args, texts):
            raise RuntimeError("kaboom")
        monkeypatch.setitem(tools._HANDLERS, "search_torah", boom)
        out = tools.run("search_torah", {"query": "x"}, texts=FakeSefaria())
        assert "failed" in out.text.lower()

    def test_every_schema_has_a_handler(self):
        names = {s["function"]["name"] for s in tools.SCHEMAS}
        assert names == set(tools._HANDLERS)

    def test_every_result_carries_a_note_for_the_ui(self):
        fake = FakeSefaria(hits=[HIT])
        for name, args in [("search_torah", {"query": "Ana BeKoach"}),
                           ("read_text", {"ref": "X 1:1"}),
                           ("siddur_page", {"prayer": "shema"})]:
            assert tools.run(name, args, texts=fake).note
