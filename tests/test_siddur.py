"""Siddur corpus tests — offline, against recorded Sefaria v2/v3 shapes."""

import json

import pytest

from rabbai.siddur import (
    alias_keys,
    PAIRINGS,
    ALIASES,
    SOURCES,
    Section,
    Segment,
    SiddurCorpus,
    SiddurFetcher,
    SiddurNotFetched,
    fetch_all,
    is_instruction,
    resolve_alias,
    siddur_dir,
    slugify,
    strip_niqqud,
)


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
    """Serves recorded payloads keyed by (url fragment, version param)."""

    def __init__(self, index_payload, texts):
        self.index_payload = index_payload
        self.texts = texts
        self.requested = []

    def get(self, url, params=None, **kwargs):
        params = params or {}
        self.requested.append((url, params.get("version")))
        if "v2/index" in url:
            return FakeResponse(self.index_payload)
        for ref_fragment, by_version in self.texts.items():
            if ref_fragment in url:
                version = params.get("version", "")
                lang = version.split("|")[0]
                payload = by_version.get(lang)
                if payload is None:
                    return FakeResponse({"versions": []})
                return FakeResponse({"versions": [{"text": payload}]})
        return FakeResponse({"versions": []})


INDEX = {
    "title": "Weekday Siddur Sefard Linear",
    "schema": {
        "title": "Weekday Siddur Sefard Linear",
        "heTitle": "סידור נוסח ספרד",
        "nodes": [
            {
                "title": "The Morning Prayers",
                "heTitle": "תפילות הבוקר",
                "nodes": [
                    {"title": "Ma Tovu", "heTitle": "מה טובו", "depth": 1},
                    {"title": "Aleinu", "heTitle": "עלינו", "depth": 1},
                ],
            },
            {"title": "Birkas Hamazon", "heTitle": "ברכת המזון", "depth": 1},
        ],
    },
}

TEXTS = {
    "Ma%20Tovu": {
        "hebrew": ["מַה טֹּֽבוּ", "<small>עומדים</small>", "אֹהָלֶֽיךָ"],
        "english": ["How goodly are", "<small>Recite while standing</small>", "your tents"],
    },
    "Aleinu": {
        "hebrew": ["עָלֵֽינוּ לְשַׁבֵּֽחַ"],
        "english": ["It is our duty to praise"],
    },
    "Birkas%20Hamazon": {
        "hebrew": ["בָּרוּךְ אַתָּה", "אֱלֹהֵֽינוּ"],
        "english": ["Blessed are You"],  # ragged on purpose
    },
}


@pytest.fixture
def fetcher(monkeypatch):
    session = FakeSession(INDEX, TEXTS)
    monkeypatch.setattr("rabbai.siddur._session", lambda: session)
    f = SiddurFetcher(workers=2)
    f._fake = session
    return f


# ---------- text helpers ----------


def test_slugify_normalizes_punctuation_and_case():
    assert slugify("Baruch She'amar") == "baruch-she-amar"
    assert slugify("  Mourner's  Kaddish ") == "mourner-s-kaddish"


def test_strip_niqqud_leaves_consonants():
    assert strip_niqqud("שָׁלוֹם") == "שלום"


def test_is_instruction_detects_pure_rubric():
    assert is_instruction("<small>Recite while standing</small>")


def test_is_instruction_ignores_segment_that_also_has_liturgy():
    assert not is_instruction("<small>note</small> בָּרוּךְ אַתָּה")


def test_is_instruction_false_for_plain_text():
    assert not is_instruction("בָּרוּךְ אַתָּה")
    assert not is_instruction("")


# ---------- index walking ----------


def test_node_refs_flattens_nested_schema(fetcher):
    refs = fetcher.node_refs("Weekday Siddur Sefard Linear")
    trails = [t for t, _ in refs]
    assert trails == [
        ["Weekday Siddur Sefard Linear", "The Morning Prayers", "Ma Tovu"],
        ["Weekday Siddur Sefard Linear", "The Morning Prayers", "Aleinu"],
        ["Weekday Siddur Sefard Linear", "Birkas Hamazon"],
    ]
    assert refs[0][1] == "מה טובו"


# ---------- section building ----------


def _source(role="translation"):
    return next(s for s in SOURCES if s.role == role)


def test_section_aligns_hebrew_and_english_by_index(fetcher):
    src = _source()
    sec = fetcher.section(src, ["Weekday Siddur Sefard Linear", "Aleinu"], "עלינו")
    assert len(sec.segments) == 1
    assert sec.segments[0].hebrew.startswith("עָלֵֽינוּ")
    assert sec.segments[0].english == "It is our duty to praise"
    assert sec.has_english


def test_section_tags_instruction_segments(fetcher):
    src = _source()
    sec = fetcher.section(
        src, ["Weekday Siddur Sefard Linear", "The Morning Prayers", "Ma Tovu"], ""
    )
    kinds = [s.kind for s in sec.segments]
    assert kinds == ["text", "instruction", "text"]
    # The rubric keeps its words, just flagged — tags are stripped.
    assert sec.segments[1].english == "Recite while standing"


def test_section_pads_ragged_sources_without_misaligning(fetcher):
    """A shorter English list must not shift later Hebrew onto wrong translations."""
    src = _source()
    sec = fetcher.section(src, ["Weekday Siddur Sefard Linear", "Birkas Hamazon"], "")
    assert len(sec.segments) == 2
    assert sec.segments[0].english == "Blessed are You"
    assert sec.segments[1].english == ""
    assert sec.segments[1].hebrew.startswith("אֱלֹהֵ")


def test_section_pins_the_requested_version(fetcher):
    src = _source()
    fetcher.section(src, ["Weekday Siddur Sefard Linear", "Aleinu"], "")
    versions = [v for _, v in fetcher._fake.requested if v]
    assert any(v.startswith("english|The Metsudah") for v in versions)
    assert any(v.startswith("hebrew|The Metsudah") for v in versions)


def test_fetch_source_drops_empty_sections(fetcher, monkeypatch):
    src = _source()
    sections = fetcher.fetch_source(src)
    assert {s.title for s in sections} == {"Ma Tovu", "Aleinu", "Birkas Hamazon"}


# ---------- corpus ----------


def _corpus():
    return SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Shacharit, Upon Arising",
                title="Upon Arising",
                trail=["Weekday Siddur Chabad", "Shacharit", "Upon Arising"],
                source_key="chabad_weekday",
                nusach="Nusach Ari (Chabad)",
                segments=[Segment(hebrew="מוֹדֶה אֲנִי", english="")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Upon Arising in the Morning",
                title="Upon Arising in the Morning",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Upon Arising in the Morning"],
                source_key="metsudah_weekday",
                nusach="Nusach Sefard",
                segments=[Segment(hebrew="מוֹדֶה אֲנִי", english="I give thanks")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei",
                title="Shemoneh Esrei",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Shemoneh Esrei"],
                source_key="metsudah_weekday",
                nusach="Nusach Sefard",
                segments=[
                    Segment(hebrew="אֲדֹנָי שְׂפָתַי", english="My Lord, open my lips"),
                    Segment(english="Recite while standing", kind="instruction"),
                ],
            ),
        ]
    )


def test_search_exact_title_wins():
    hits = _corpus().search("Shemoneh Esrei")
    assert hits[0].title == "Shemoneh Esrei"


def test_search_resolves_transliterated_alias():
    hits = _corpus().search("modeh ani")
    assert hits, "alias 'modeh ani' should reach the Upon Arising sections"
    assert all("Upon Arising" in h.title for h in hits)


def test_search_alias_amidah_finds_shemoneh_esrei():
    hits = _corpus().search("amidah")
    assert hits[0].title == "Shemoneh Esrei"


def test_search_exact_title_outranks_translated_prefix_match():
    """An exact title match wins even though the rival has English.

    The Chabad section *is* the nusach being davened, so it is the right
    primary answer; `counterpart` is what supplies its translation.
    """
    hits = _corpus().search("Upon Arising")
    assert hits[0].source_key == "chabad_weekday"
    assert not hits[0].has_english


def test_search_prefers_translated_section_at_equal_relevance():
    """Same title, same match tier — the translated one should lead."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="A, Aleinu",
                title="Aleinu",
                trail=["A", "Aleinu"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="עָלֵֽינוּ")],
            ),
            Section(
                ref="B, Aleinu",
                title="Aleinu",
                trail=["B", "Aleinu"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="עָלֵֽינוּ", english="It is our duty")],
            ),
        ]
    )
    assert corpus.search("Aleinu")[0].has_english


# ---------- pairing nusach to translation ----------


def test_counterpart_pairs_untranslated_chabad_with_metsudah():
    corpus = _corpus()
    chabad = corpus.by_ref("Weekday Siddur Chabad, Shacharit, Upon Arising")
    match = corpus.counterpart(chabad)
    assert match is not None
    assert match.source_key == "metsudah_weekday"
    assert match.has_english


def test_counterpart_bridges_differing_titles_via_alias_graph():
    """'The Amidah' and 'Shemoneh Esrei' share no words but are one prayer."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Shacharit, The Amidah",
                title="The Amidah",
                trail=["Weekday Siddur Chabad", "Shacharit", "The Amidah"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="אֲדֹנָי שְׂפָתַי")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei",
                title="Shemoneh Esrei",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Shemoneh Esrei"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="אֲדֹנָי שְׂפָתַי", english="My Lord, open my lips")],
            ),
        ]
    )
    chabad = corpus.sections[0]
    assert corpus.counterpart(chabad).title == "Shemoneh Esrei"


def test_counterpart_returns_none_when_already_translated():
    corpus = _corpus()
    sec = corpus.by_ref(
        "Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei"
    )
    assert corpus.counterpart(sec) is None


def test_counterpart_never_matches_within_the_same_source():
    corpus = SiddurCorpus(
        [
            Section(
                ref="X, Aleinu",
                title="Aleinu",
                trail=["X", "Aleinu"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="עָלֵֽינוּ")],
            ),
            Section(
                ref="X, Aleinu Again",
                title="Aleinu Again",
                trail=["X", "Aleinu Again"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="עָלֵֽינוּ", english="ours")],
            ),
        ]
    )
    assert corpus.counterpart(corpus.sections[0]) is None


def test_translated_returns_pair():
    corpus = _corpus()
    nusach, english = corpus.translated("Upon Arising")
    assert nusach.source_key == "chabad_weekday"
    assert english is not None and english.has_english


def test_translated_returns_same_section_when_already_translated():
    corpus = _corpus()
    nusach, english = corpus.translated("Shemoneh Esrei")
    assert nusach is english


def test_translated_on_miss_returns_none_pair():
    assert _corpus().translated("no such prayer") == (None, None)


def test_alias_keys_links_synonymous_titles():
    assert alias_keys("The Amidah") & alias_keys("Shemoneh Esrei")


# ---------- the pinned pairing table ----------


def test_pinned_pairing_beats_the_heuristic():
    """A pinned entry wins even when the heuristic prefers something else."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Bedtime Shema",
                title="Bedtime Shema",
                trail=["Weekday Siddur Chabad", "Bedtime Shema"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="שְׁמַע")],
            ),
            # The word-overlap trap: a different prayer sharing "Shema".
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, The Blessings of Shema",
                title="The Blessings of Shema",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "The Blessings of Shema"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="בָּרְכוּ", english="Bless")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, Prayer Before Retiring at Night",
                title="Prayer Before Retiring at Night",
                trail=["Weekday Siddur Sefard Linear", "Prayer Before Retiring at Night"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="שְׁמַע", english="Hear")],
            ),
        ]
    )
    match = corpus.counterpart(corpus.sections[0])
    assert match.title == "Prayer Before Retiring at Night"


def test_pinned_empty_tuple_suppresses_the_heuristic():
    """'No equivalent' is an assertion, not a gap to be filled by a guess."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Kapparot",
                title="Kapparot",
                trail=["Weekday Siddur Chabad", "Kapparot"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="כַּפָּרוֹת")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, Kapparot Service",
                title="Kapparot Service",
                trail=["Weekday Siddur Sefard Linear", "Kapparot Service"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="כַּפָּרוֹת", english="atonements")],
            ),
        ]
    )
    assert corpus.counterparts(corpus.sections[0]) == []


def test_counterparts_returns_every_section_of_a_split_service():
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Mincha, Korbanot",
                title="Korbanot",
                trail=["Weekday Siddur Chabad", "Mincha", "Korbanot"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="קָרְבָּנוֹת")],
            ),
        ]
        + [
            Section(
                ref=f"Weekday Siddur Sefard Linear, The Morning Prayers, {t}",
                title=t,
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", t],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="x", english="y")],
            )
            for t in (
                "Korbanos (Sacrificial Offerings)",
                "Korban Tamid (Daily Offering)",
                "Ketores (Incense Offering)",
            )
        ]
    )
    assert len(corpus.counterparts(corpus.sections[0])) == 3


def test_counterparts_skips_pinned_refs_absent_from_the_corpus():
    """A stale pin must degrade to fewer matches, never crash."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Hallel",
                title="Hallel",
                trail=["Weekday Siddur Chabad", "Hallel"],
                source_key="chabad_weekday",
                segments=[Segment(hebrew="הַלֵּל")],
            )
        ]
    )
    assert corpus.counterparts(corpus.sections[0]) == []


def test_pairings_target_only_translation_sources():
    prefixes = ("Weekday Siddur Sefard Linear,", "Shabbat Siddur Sefard Linear,")
    for chabad_ref, targets in PAIRINGS.items():
        assert chabad_ref.startswith("Weekday Siddur Chabad,"), chabad_ref
        for t in targets:
            assert t.startswith(prefixes), f"{chabad_ref} -> {t}"


def _dup_corpus():
    """Chabad plus both Metsudah volumes carrying the same prayer."""
    return SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Chabad, Shacharit, Aleinu",
                title="Aleinu",
                trail=["Weekday Siddur Chabad", "Shacharit", "Aleinu"],
                source_key="chabad_weekday",
                nusach="Nusach Ari (Chabad)",
                segments=[Segment(hebrew="עָלֵֽינוּ")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Aleinu",
                title="Aleinu",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Aleinu"],
                source_key="metsudah_weekday",
                nusach="Nusach Sefard",
                segments=[Segment(hebrew="עָלֵֽינוּ", english="It is our duty")],
            ),
            Section(
                ref="Shabbat Siddur Sefard Linear, The Morning Prayers, Aleinu",
                title="Aleinu",
                trail=["Shabbat Siddur Sefard Linear", "The Morning Prayers", "Aleinu"],
                source_key="metsudah_shabbat",
                nusach="Nusach Sefard",
                segments=[Segment(hebrew="עָלֵֽינוּ", english="It is our duty")],
            ),
        ]
    )


def test_search_dedupes_the_two_metsudah_volumes():
    """Weekday and Shabbat share most of the morning service."""
    titles = [s.source_key for s in _dup_corpus().search("Aleinu")]
    assert "metsudah_shabbat" not in titles, "Shabbat volume duplicates weekday"
    assert titles.count("metsudah_weekday") == 1


def test_find_nusach_prefers_the_davened_text_over_the_translation():
    assert _dup_corpus().find_nusach("Aleinu").source_key == "chabad_weekday"


def test_find_nusach_falls_back_when_no_nusach_section_matches():
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Sefard Linear, Havdalah",
                title="Havdalah",
                trail=["Weekday Siddur Sefard Linear", "Havdalah"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="הַבְדָּלָה", english="Havdalah")],
            )
        ]
    )
    assert corpus.find_nusach("Havdalah").source_key == "metsudah_weekday"


def test_find_nusach_returns_none_on_miss():
    assert _dup_corpus().find_nusach("no such prayer") is None


def test_alias_fragment_order_breaks_ties_toward_the_specific_title():
    """'modeh ani' must not land on 'Blessings Upon Arising' (a different prayer)."""
    corpus = SiddurCorpus(
        [
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Blessings Upon Arising",
                title="Blessings Upon Arising",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Blessings Upon Arising"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="x", english="y")],
            ),
            Section(
                ref="Weekday Siddur Sefard Linear, The Morning Prayers, Upon Arising in the Morning",
                title="Upon Arising in the Morning",
                trail=["Weekday Siddur Sefard Linear", "The Morning Prayers", "Upon Arising in the Morning"],
                source_key="metsudah_weekday",
                segments=[Segment(hebrew="x", english="y")],
            ),
        ]
    )
    assert corpus.search("modeh ani")[0].title == "Upon Arising in the Morning"
    # And the neighbouring prayer still resolves to its own section.
    assert corpus.search("netilat yadayim")[0].title == "Blessings Upon Arising"


def test_pairings_have_no_duplicate_targets():
    for ref, targets in PAIRINGS.items():
        assert len(targets) == len(set(targets)), f"{ref} repeats a target"


def test_search_translated_only_filters_untranslated():
    hits = _corpus().search("Upon Arising", translated_only=True)
    assert hits and all(h.has_english for h in hits)


def test_search_matches_hebrew_body_ignoring_niqqud():
    hits = _corpus().search("מודה אני")
    assert hits, "unvocalized Hebrew should match vocalized body text"


def test_search_empty_query_returns_nothing():
    assert _corpus().search("   ") == []


def test_by_ref_roundtrip():
    c = _corpus()
    assert c.by_ref("Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei").title == "Shemoneh Esrei"
    assert c.by_ref("nope") is None


def test_segment_count_and_len():
    c = _corpus()
    assert len(c) == 3
    assert c.segment_count == 4


def test_as_context_pairs_hebrew_with_english():
    sec = _corpus().by_ref(
        "Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei"
    )
    out = sec.as_context()
    assert "Shemoneh Esrei" in out
    assert "Nusach Sefard" in out
    assert "My Lord, open my lips" in out
    assert "[Recite while standing]" in out


def test_as_context_can_omit_instructions():
    sec = _corpus().by_ref(
        "Weekday Siddur Sefard Linear, The Morning Prayers, Shemoneh Esrei"
    )
    out = sec.as_context(instructions=False)
    assert "Recite while standing" not in out


def test_section_dict_roundtrip():
    sec = _corpus().sections[2]
    restored = Section.from_dict(json.loads(json.dumps(sec.to_dict())))
    assert restored.ref == sec.ref
    assert [s.kind for s in restored.segments] == [s.kind for s in sec.segments]
    assert restored.segments[0].english == sec.segments[0].english


# ---------- persistence ----------


def test_load_without_fetch_raises_actionable_error(tmp_path, monkeypatch):
    from rabbai.config import Config

    cfg = Config()
    cfg.db_path = tmp_path / "rabbai.db"
    monkeypatch.setattr("rabbai.siddur.default_config", cfg)
    with pytest.raises(SiddurNotFetched) as exc:
        SiddurCorpus.load(cfg)
    assert "fetch" in str(exc.value)


def test_fetch_all_writes_manifest_with_attribution(tmp_path, monkeypatch, fetcher):
    from rabbai.config import Config

    cfg = Config()
    cfg.db_path = tmp_path / "rabbai.db"
    monkeypatch.setattr("rabbai.siddur.default_config", cfg)

    manifest = fetch_all(cfg, workers=2)
    out = siddur_dir(cfg)
    assert (out / "manifest.json").exists()
    assert manifest["attribution"]
    # CC-BY obliges us to carry the credit downstream.
    assert any("Metsudah" in a for a in manifest["attribution"])
    assert any("CC-BY" in s["license"] for s in manifest["sources"])

    reloaded = SiddurCorpus.load(cfg)
    assert len(reloaded) > 0
    assert reloaded.manifest["attribution"] == manifest["attribution"]


# ---------- aliases ----------


def test_resolve_alias_is_punctuation_insensitive():
    assert resolve_alias("Shemoneh Esrei") == resolve_alias("shemoneh-esrei")
    assert resolve_alias("not a prayer") == ()


def test_every_alias_target_is_nonempty():
    for name, targets in ALIASES.items():
        assert targets, f"alias {name!r} has no targets"
        assert all(t.strip() for t in targets), f"alias {name!r} has a blank target"
