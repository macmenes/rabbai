"""Sefaria client tests — offline, against recorded v3 response shapes."""

import pytest

from rabbai.sefaria import Passage, SefariaClient, SefariaError, _flatten, strip_html


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    """Serves recorded payloads keyed by a substring of the URL."""

    def __init__(self, routes):
        self.routes = routes
        self.requested = []

    def get(self, url, **kwargs):
        self.requested.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                return FakeResponse(payload)
        return FakeResponse({}, status=404)


CALENDAR = {
    "date": "2026-08-03",
    "calendar_items": [
        {
            "title": {"en": "Parashat Hashavua", "he": "פרשת השבוע"},
            "displayValue": {"en": "Re'eh", "he": "ראה"},
            "ref": "Deuteronomy 11:26-16:17",
            "extraDetails": {"aliyot": ["Deuteronomy 11:26-12:10", "Deuteronomy 12:11-12:28"]},
        },
        {
            "title": {"en": "Haftarah", "he": "הפטרה"},
            "displayValue": {"en": "Isaiah 54:11-55:5"},
            "ref": "Isaiah 54:11-55:5",
        },
    ],
}


class TestHelpers:
    def test_strip_html_drops_footnotes_entirely(self):
        raw = (
            'See<sup class="footnote-marker">1</sup>'
            '<i class="footnote">Meaning uncertain.</i> this &amp; that'
        )
        assert strip_html(raw) == "See this & that"

    def test_strip_html_keeps_word_boundaries_across_blocks(self):
        assert strip_html("<p>one</p><p>two</p>") == "one two"

    def test_strip_html_unwraps_inline_emphasis(self):
        assert strip_html("the <b>Rambam</b> holds") == "the Rambam holds"

    def test_strip_html_on_empty(self):
        assert strip_html("") == ""
        assert strip_html(None) == ""

    def test_flatten_handles_string(self):
        assert _flatten("one verse") == ["one verse"]

    def test_flatten_handles_flat_list(self):
        assert _flatten(["a", "b"]) == ["a", "b"]

    def test_flatten_handles_nested_chapters(self):
        assert _flatten([["a", "b"], ["c"]]) == ["a", "b", "c"]

    def test_flatten_drops_empty_and_none(self):
        assert _flatten(["a", "", None, []]) == ["a"]

    def test_flatten_of_none_is_empty(self):
        assert _flatten(None) == []


class TestParsha:
    def test_reads_current_parsha(self):
        client = SefariaClient(session=FakeSession({"calendars": CALENDAR}))
        p = client.parsha()
        assert p.name == "Re'eh"
        assert p.he_name == "ראה"
        assert p.ref == "Deuteronomy 11:26-16:17"
        assert p.aliyot[0] == "Deuteronomy 11:26-12:10"
        assert p.haftarah == "Isaiah 54:11-55:5"

    def test_missing_parsha_raises(self):
        client = SefariaClient(session=FakeSession({"calendars": {"calendar_items": []}}))
        with pytest.raises(SefariaError, match="Parashat Hashavua"):
            client.parsha()

    def test_calendar_flattens_items(self):
        client = SefariaClient(session=FakeSession({"calendars": CALENDAR}))
        items = client.calendar()
        assert {i["title"] for i in items} == {"Parashat Hashavua", "Haftarah"}


class TestText:
    def test_parses_v3_versions_array(self):
        session = FakeSession({
            "v3/texts": {
                "versions": [{"text": ["רְאֵה", "אֶת־הַבְּרָכָה"]}],
                "heRef": "דברים י״א:כ״ו",
            }
        })
        passage = SefariaClient(session=session).text("Deuteronomy 11:26")
        assert len(passage.hebrew) == 2
        assert passage.he_ref == "דברים י״א:כ״ו"
        assert not passage.is_empty

    def test_empty_ref_raises(self):
        with pytest.raises(SefariaError, match="Empty reference"):
            SefariaClient(session=FakeSession({})).text("")

    def test_missing_versions_yields_empty_passage(self):
        session = FakeSession({"v3/texts": {"versions": []}})
        assert SefariaClient(session=session).text("Nowhere 1:1").is_empty

    def test_rashi_prefixes_the_ref(self):
        session = FakeSession({"v3/texts": {"versions": [{"text": ["comment"]}]}})
        SefariaClient(session=session).rashi_on("Deuteronomy 11:26")
        assert any("Rashi%20on" in url or "Rashi on" in url for url in session.requested)


class TestPassageRendering:
    def test_pairs_hebrew_with_english(self):
        passage = Passage(ref="X 1:1", hebrew=["עברית"], english=["English"])
        rendered = passage.as_context()
        assert "X 1:1" in rendered
        assert "עברית" in rendered
        assert "English" in rendered

    def test_truncates_long_passages(self):
        passage = Passage(
            ref="Long 1:1",
            hebrew=[f"h{i}" for i in range(60)],
            english=[f"e{i}" for i in range(60)],
        )
        rendered = passage.as_context(limit=10)
        assert "50 more verses not shown" in rendered

    def test_handles_hebrew_only(self):
        passage = Passage(ref="X", hebrew=["עברית"], english=[])
        assert "עברית" in passage.as_context()
