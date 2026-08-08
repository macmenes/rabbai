"""Siddur corpus — Nusach Ari (Tehillat Hashem) Hebrew with English translation.

Why this shape, and not a scrape of a PDF:

The Kehot edition of *Siddur Tehillat Hashem* — its typesetting, and Rabbi
Nissen Mangel's English — is under copyright. What is *not* under copyright is
the liturgy itself, and there are freely-licensed editions of both halves of
what we need. So the corpus is assembled from two Sefaria sources:

  1. `Weekday Siddur Chabad` — the Nusach Ari Hebrew, i.e. the actual text of
     Tehillat Hashem. Sourced from Wikisource (public domain). This is the
     authoritative *nusach* backbone. Its English on Sefaria is ~5% complete,
     which is why it cannot stand alone.

  2. `Weekday Siddur Sefard Linear` / `Shabbat Siddur Sefard Linear` — the
     Metsudah Linear Siddur (1981), CC-BY. Phrase-by-phrase aligned Hebrew and
     English at 100% coverage, ~25,700 segments. Nusach Sefard, from which
     Nusach Ari derives; for the overwhelming majority of the liturgy the two
     are word-identical, and where they diverge the Chabad backbone is the one
     to trust.

So: Chabad for *what is actually davened*, Metsudah for *what it means*. Both are
redistributable; CC-BY requires attribution, which `ATTRIBUTION` carries and
`fetch_all` writes into the manifest.

Segments arrive as parallel lists — index *i* of the Hebrew is index *i* of the
English — which is what makes a linear siddur worth using here.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import requests

from .config import Config, config as default_config
from .sefaria import SefariaError, strip_html


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """One Sefaria book that contributes to the corpus.

    `he_version` / `en_version` pin an exact version title. Sefaria will happily
    serve a *different* default translation if an editor promotes one, and a
    siddur that silently changes its English between fetches is worse than no
    siddur at all — so both are pinned.
    """

    key: str
    book: str
    nusach: str
    role: str  # "nusach" (Hebrew backbone) | "translation" (aligned he+en)
    he_version: str | None = None
    en_version: str | None = None
    license: str = ""
    attribution: str = ""


SOURCES: tuple[Source, ...] = (
    Source(
        key="chabad_weekday",
        book="Weekday Siddur Chabad",
        nusach="Nusach Ari (Chabad)",
        role="nusach",
        he_version="Wikisource",
        license="Public domain (Wikisource)",
        attribution="Weekday Siddur Chabad, Hebrew via Wikisource, from Sefaria.",
    ),
    Source(
        key="metsudah_weekday",
        book="Weekday Siddur Sefard Linear",
        nusach="Nusach Sefard",
        role="translation",
        he_version=(
            "The Metsudah siddur: a new linear siddur with English translation "
            "by Avrohom Davis, 1981"
        ),
        en_version=(
            "The Metsudah siddur: a new linear siddur with English translation "
            "by Avrohom Davis, 1981"
        ),
        license="CC-BY",
        attribution=(
            "The Metsudah Siddur: a new linear siddur with English translation "
            "by Avrohom Davis, Metsudah Publications, 1981. Licensed CC-BY, "
            "via Sefaria."
        ),
    ),
    Source(
        key="metsudah_shabbat",
        book="Shabbat Siddur Sefard Linear",
        nusach="Nusach Sefard",
        role="translation",
        he_version="The Metsudah Siddur, Metsudah Publications, 1981 - HE",
        en_version="The Metsudah Siddur, Metsudah Publications, 1981 - EN",
        license="CC-BY",
        attribution=(
            "The Metsudah Siddur, Metsudah Publications, 1981. "
            "Licensed CC-BY, via Sefaria."
        ),
    ),
)

ATTRIBUTION = [s.attribution for s in SOURCES]

#: Source keys carrying the nusach backbone rather than a translation.
_NUSACH_SOURCE_KEYS = frozenset(s.key for s in SOURCES if s.role == "nusach")


# --------------------------------------------------------------------------
# text cleaning
# --------------------------------------------------------------------------

# Metsudah wraps its rubrics — "recite while standing", "on a fast day, add…" —
# in <small>. They are instructions *about* the prayer, not the prayer, and
# RabbAI must never teach one as if it were liturgy. Detected before the
# tags are stripped, since afterwards the distinction is unrecoverable.
_INSTRUCTION_RE = re.compile(r"<small[^>]*>", re.IGNORECASE)

_NIQQUD_RE = re.compile(r"[֑-ׇ]")
_NONWORD_RE = re.compile(r"[^\w\s]", re.UNICODE)


def is_instruction(raw: str) -> bool:
    """True if a raw segment is a rubric rather than liturgy."""
    if not raw:
        return False
    stripped = strip_html(raw)
    if not stripped:
        return False
    # A segment that merely *contains* a small note alongside real text is
    # still liturgy; only a wholly-<small> segment is a pure rubric.
    without_small = re.sub(
        r"<small[^>]*>.*?</small>", "", raw, flags=re.IGNORECASE | re.DOTALL
    )
    return bool(_INSTRUCTION_RE.search(raw)) and not strip_html(without_small)


def strip_niqqud(text: str) -> str:
    """Drop vowel points and cantillation — for search, never for display."""
    return _NIQQUD_RE.sub("", unicodedata.normalize("NFD", text))


def slugify(text: str) -> str:
    out = _NONWORD_RE.sub(" ", text.lower())
    return "-".join(out.split())


# --------------------------------------------------------------------------
# aliases
# --------------------------------------------------------------------------

# People ask for prayers by the name they know them by — almost always the
# opening words ("Modeh Ani", "Ashrei"), a transliteration whose spelling is
# anyone's guess ("Shemoneh Esrei" / "Shmoneh Esrai"), or a Yiddish-inflected
# nickname ("bentching"). Section titles in both source books are editorial
# English ("Upon Arising in the Morning"), so a literal title match misses.
# Each alias maps to title fragments that do appear; matching is substring, so
# fragments stay short.
ALIASES: dict[str, tuple[str, ...]] = {
    # Fragment order matters: the first to match scores highest, so the more
    # specific title goes first. "Blessings Upon Arising" is netilat yadayim
    # and the morning berachos — a different prayer that merely shares words.
    "modeh ani": ("Upon Arising in the Morning", "Upon Arising"),
    "moda ani": ("Upon Arising in the Morning", "Upon Arising"),
    "netilat yadayim": ("Blessings Upon Arising",),
    "netilas yadayim": ("Blessings Upon Arising",),
    "tallis": ("Tallis", "Tallit"),
    "tallit": ("Tallis", "Tallit"),
    "tzitzit": ("Tzitzit", "Tallis"),
    "tefillin": ("Tefillin",),
    "birchos hashachar": ("Morning Blessings",),
    "birkot hashachar": ("Morning Blessings",),
    "elokai neshama": ("Blessings Upon Arising", "Morning Blessings"),
    "akeidah": ("Akeidah",),
    "korbanot": ("Korbanos", "Korbanot", "Korban Tamid"),
    "korbanos": ("Korbanos", "Korban Tamid"),
    "ketoret": ("Ketores",),
    "ketores": ("Ketores",),
    "pesukei dezimra": ("Pesukei Dezimra", "Baruch She'amar", "Yishtabach"),
    "psukei dzimra": ("Pesukei Dezimra", "Baruch She'amar", "Yishtabach"),
    "baruch sheamar": ("Baruch She'amar",),
    "ashrei": ("Ashrei",),
    "hallelukah": ("Ashrei", "Psalm"),
    "az yashir": ("Shiras Hayam",),
    "shiras hayam": ("Shiras Hayam",),
    "yishtabach": ("Yishtabach",),
    "yotzer or": ("Blessings of Shema", "Blessings of the Shema"),
    "shema": ("Recitation of Shema", "Blessings of Shema", "Bedtime Shema"),
    "krias shema": ("Recitation of Shema",),
    "amidah": ("Amidah", "Shemoneh Esrei"),
    "amida": ("Amidah", "Shemoneh Esrei"),
    "shemoneh esrei": ("Shemoneh Esrei", "Amidah"),
    "shmoneh esrei": ("Shemoneh Esrei", "Amidah"),
    "shemona esrei": ("Shemoneh Esrei", "Amidah"),
    "kedusha": ("Kedusha", "Divine Sanctification"),
    "tachanun": ("Tachanun", "Tachnun"),
    "avinu malkeinu": ("Avinu Malkeinu",),
    "vehu rachum": ("Vehu Rachum",),
    "aleinu": ("Aleinu",),
    "kaddish": ("Kaddish",),
    "mourners kaddish": ("Mourner's Kaddish",),
    "kaddish derabbanan": ("Kaddish d'Rabanan", "Kaddish DeRabbanan"),
    "shir shel yom": ("Psalm of the Day", "Song of the Day"),
    "ein keloheinu": ("Ein Keloheinu", "Ein Kelokeinu"),
    "adon olam": ("Adon Olam",),
    "yigdal": ("Yigdal",),
    "ma tovu": ("Ma Tovu",),
    "ani maamin": ("Thirteen Principles",),
    "thirteen principles": ("Thirteen Principles",),
    "birkat hamazon": ("Birkat HaMazon", "Birkas Hamazon", "Grace After Meals"),
    "birkas hamazon": ("Birkat HaMazon", "Birkas Hamazon", "Grace After Meals"),
    "bentching": ("Birkat HaMazon", "Birkas Hamazon", "Grace After Meals"),
    "benching": ("Birkat HaMazon", "Birkas Hamazon", "Grace After Meals"),
    "grace after meals": ("Birkat HaMazon", "Birkas Hamazon", "Grace After Meals"),
    "al hamichya": ("Berakha Acharona", "Berachah Acharonah"),
    "tefilas haderech": ("Travelers' Prayer",),
    "tefillat haderech": ("Travelers' Prayer",),
    "travelers prayer": ("Travelers' Prayer",),
    "krias shema al hamita": ("Bedtime Shema", "Before Retiring"),
    "bedtime shema": ("Bedtime Shema", "Before Retiring"),
    "sefiras haomer": ("Sefirat HaOmer", "Counting the Omer"),
    "sefirat haomer": ("Sefirat HaOmer", "Counting the Omer"),
    "counting the omer": ("Sefirat HaOmer", "Counting the Omer"),
    "kiddush levana": ("Kiddush Levanah",),
    "kiddush": ("Kiddush",),
    "havdalah": ("Havdalah",),
    "hallel": ("Hallel",),
    "musaf": ("Musaf",),
    "maariv": ("Maariv", "Evening"),
    "arvit": ("Maariv", "Evening"),
    "shacharit": ("Shacharit", "Morning Prayers"),
    "shacharis": ("Shacharit", "Morning Prayers"),
    "mincha": ("Mincha", "Minchah", "Afternoon"),
    "lecha dodi": ("Lecha Dodi", "Lecho Dodi"),
    "kabbalas shabbos": ("Kabbalas Shabbos", "Kabbalat Shabbat"),
    "yizkor": ("Yizkor",),
    "birkas kohanim": ("Birkas Kohanim", "Priestly"),
    "duchening": ("Birkas Kohanim", "Priestly"),
    "hamotzi": ("Various Blessings", "Blessings"),
    "brit milah": ("Circumcision",),
    "bris": ("Circumcision",),
    "pidyon haben": ("Pidyon HaBen",),
    "sheva brachot": ("Sheva Berakhot", "Sheva Berachos"),
    "hataras nedarim": ("Annulment of Vows",),
    "kapparot": ("Kapparot",),
    "ushpizin": ("Ushpizin",),
    "tal": ("Prayer for Dew",),
    "geshem": ("Prayer for Rain",),
}

# Normalized once so lookup tolerates punctuation and spacing.
_ALIAS_BY_SLUG: dict[str, tuple[str, ...]] = {
    slugify(k): v for k, v in ALIASES.items()
}


def resolve_alias(query: str) -> tuple[str, ...]:
    """Title fragments a colloquial prayer name should match, or ()."""
    return _ALIAS_BY_SLUG.get(slugify(query), ())


def alias_keys(title: str) -> frozenset[str]:
    """Which aliases a section title answers to.

    Read in reverse, the alias table is a synonym graph: 'The Amidah' and
    'Shemoneh Esrei' are different titles for one prayer precisely because both
    appear under the same alias entries. That is what lets a Chabad section find
    its Metsudah translation when the two books name the prayer differently.
    """
    low = title.lower()
    return frozenset(
        slug
        for slug, targets in _ALIAS_BY_SLUG.items()
        if any(t.lower() in low for t in targets)
    )


_STOPWORDS = {"the", "of", "for", "a", "and", "on", "in", "to"}


def _title_tokens(title: str) -> frozenset[str]:
    return frozenset(slugify(title).split("-")) - _STOPWORDS


# --------------------------------------------------------------------------
# nusach → translation pairings
# --------------------------------------------------------------------------

_W = "Weekday Siddur Sefard Linear"
_S = "Shabbat Siddur Sefard Linear"

# The 40-odd Chabad sections with no usable English, each pinned to the
# Metsudah section(s) that translate them.
#
# A heuristic got most of these right and a handful badly wrong — it paired
# "Bedtime Shema" with "The Blessings of Shema" (a different prayer entirely,
# on a shared word) and sent Maariv to a Yom Tov Amidah. The set is small,
# closed, and known, so it is enumerated rather than guessed. An empty tuple
# is a deliberate assertion that Metsudah has no equivalent — it stops the
# fallback from inventing a bad match.
PAIRINGS: dict[str, tuple[str, ...]] = {
    # -- Shacharit --
    "Weekday Siddur Chabad, Shacharit, Upon Arising": (
        f"{_W}, The Morning Prayers, Upon Arising in the Morning",
    ),
    "Weekday Siddur Chabad, Shacharit, Tzitzit and Tallit": (
        f"{_W}, The Morning Prayers, Putting On the Tallis",
    ),
    "Weekday Siddur Chabad, Shacharit, Tefillin": (
        f"{_W}, The Morning Prayers, Putting on the Tefillin",
    ),
    "Weekday Siddur Chabad, Shacharit, Kaddish DeRabbanan": (
        f"{_W}, The Morning Prayers, Kaddish d'Rabanan",
    ),
    "Weekday Siddur Chabad, Shacharit, Hodu": (
        f"{_W}, The Morning Prayers, Hodu",
    ),
    "Weekday Siddur Chabad, Shacharit, Pesukei Dezimra": (
        f"{_W}, The Morning Prayers, Baruch She'amar",
        f"{_W}, The Morning Prayers, Mizmor Lesodah",
        f"{_W}, The Morning Prayers, Yehi Chevod",
        f"{_W}, The Morning Prayers, Ashrei",
        f"{_W}, The Morning Prayers, Shiras Hayam",
        f"{_W}, The Morning Prayers, Yishtabach",
    ),
    "Weekday Siddur Chabad, Shacharit, Blessings of the Shema": (
        f"{_W}, The Morning Prayers, The Blessings of Shema",
        f"{_W}, The Morning Prayers, Recitation of Shema",
    ),
    "Weekday Siddur Chabad, Shacharit, Torah Reading": (
        f"{_W}, The Morning Prayers, Reading of the Torah",
    ),
    "Weekday Siddur Chabad, Shacharit, Ashrei Uva LeZion": (
        f"{_W}, The Morning Prayers, Ashrei U'va L'Tzion",
    ),
    "Weekday Siddur Chabad, Shacharit, Song of the Day": (
        f"{_W}, The Morning Prayers, Psalm of the Day",
    ),
    "Weekday Siddur Chabad, Shacharit, Mourner's Kaddish": (
        f"{_W}, The Morning Prayers, Mourner's Kaddish",
    ),
    # Kaveh el Hashem closes the Aleinu that precedes it.
    "Weekday Siddur Chabad, Shacharit, Kaveh": (
        f"{_W}, The Morning Prayers, Aleinu",
    ),
    "Weekday Siddur Chabad, Shacharit, Aleinu": (
        f"{_W}, The Morning Prayers, Aleinu",
    ),
    # Rabbenu Tam here means the second pair of tefillin.
    "Weekday Siddur Chabad, Shacharit, Rabbenu Tam": (
        f"{_W}, The Morning Prayers, Putting on the Tefillin",
    ),
    "Weekday Siddur Chabad, Shacharit, Six Remembrances": (
        f"{_W}, The Morning Prayers, Six Verses of Remembrance",
    ),
    # -- Blessings --
    "Weekday Siddur Chabad, Blessings, The Travelers' Prayer": (
        f"{_W}, The Travelers' Prayer",
    ),
    "Weekday Siddur Chabad, Blessings, Various Blessings": (
        f"{_W}, Berachos Said Before Performing Mitzvos",
        f"{_W}, Berachos Said Before Eating or Drinking",
        f"{_W}, Berachos Said Upon Witnessing Phenomenal Sights",
        f"{_W}, Various Other Berachos",
    ),
    "Weekday Siddur Chabad, Blessings, Berakha Acharona": (
        f"{_W}, Concluding Blessings",
    ),
    "Weekday Siddur Chabad, Blessings, Birkat HaMazon for Circumcision": (
        f"{_W}, Birkas Hamzon for Bris Milah",
    ),
    "Weekday Siddur Chabad, Blessings, Sheva Berakhot": (
        f"{_W}, Birchas Hamazon for Sheva Berachos",
        f"{_S}, Birchas Hamazon, The Seven Marriage Blessings",
    ),
    # -- Mincha --
    "Weekday Siddur Chabad, Mincha, Korbanot": (
        f"{_W}, The Morning Prayers, Korbanos (Sacrificial Offerings)",
        f"{_W}, The Morning Prayers, Korban Tamid (Daily Offering)",
        f"{_W}, The Morning Prayers, Ketores (Incense Offering)",
    ),
    "Weekday Siddur Chabad, Mincha, Ashrei": (f"{_W}, Mincha, Ashrei",),
    "Weekday Siddur Chabad, Mincha, Tachanun": (f"{_W}, Mincha, Tachanun",),
    "Weekday Siddur Chabad, Mincha, Aleinu": (f"{_W}, Mincha, Aleinu",),
    # -- standalone services --
    # Chabad keeps Maariv as one node; Metsudah splits the service.
    "Weekday Siddur Chabad, Maariv": (
        f"{_W}, Maariv, Berachos Preceding Shema",
        f"{_W}, Maariv, Shema",
        f"{_W}, Maariv, Berachos Following Shema",
        f"{_W}, Maariv, Shemoneh Esrei",
        f"{_W}, Maariv, Aleinu",
    ),
    "Weekday Siddur Chabad, Sefirat HaOmer": (f"{_W}, Counting the Omer",),
    "Weekday Siddur Chabad, Bedtime Shema": (
        f"{_W}, Prayer Before Retiring at Night",
    ),
    "Weekday Siddur Chabad, Kiddush Levanah": (f"{_S}, Kiddush Levanah",),
    "Weekday Siddur Chabad, Lulav": (f"{_W}, Berachos on Lulav",),
    "Weekday Siddur Chabad, Hallel": (f"{_W}, Hallel",),
    "Weekday Siddur Chabad, Rosh Chodesh": (f"{_W}, Musaf for Rosh Chodesh",),
    "Weekday Siddur Chabad, Musaf for Festivals": (
        f"{_S}, Prayers for Yom Tov, Musaf for Yom Tov, Amidah",
    ),
    "Weekday Siddur Chabad, Chanukah": (f"{_W}, Chanukah Service",),
    "Weekday Siddur Chabad, Purim": (f"{_W}, Purim Service",),
    "Weekday Siddur Chabad, Blessings of Marriage Ceremony": (
        f"{_W}, Marriage Service",
        f"{_S}, Birchas Hamazon, The Seven Marriage Blessings",
    ),
    "Weekday Siddur Chabad, Order of a Circumcision": (
        f"{_W}, Service at a Circumcision",
    ),
    "Weekday Siddur Chabad, Pidyon HaBen": (f"{_W}, Redemption of the Firstborn",),
    # -- no Metsudah equivalent --
    # Hataras Nedarim, Kapparot and the Nassi readings are absent from Metsudah;
    # the Mishnayot are Mishnah text, not liturgy, so no siddur translates them.
    "Weekday Siddur Chabad, Annulment of Vows": (),
    "Weekday Siddur Chabad, Kapparot": (),
    "Weekday Siddur Chabad, Reading of the Nassi": (),
    "Weekday Siddur Chabad, Mishnayot for a Mourner": (),
}


# --------------------------------------------------------------------------
# corpus model
# --------------------------------------------------------------------------


@dataclass
class Segment:
    """One aligned line. `english` is "" where the source has no translation."""

    hebrew: str = ""
    english: str = ""
    kind: str = "text"  # "text" | "instruction"


@dataclass
class Section:
    """One prayer or unit — 'Aleinu', 'The Amidah', 'Birkat HaMazon'."""

    ref: str
    title: str
    he_title: str = ""
    trail: list[str] = field(default_factory=list)
    source_key: str = ""
    nusach: str = ""
    segments: list[Segment] = field(default_factory=list)

    @property
    def slug(self) -> str:
        return slugify(self.title)

    @property
    def has_english(self) -> bool:
        return any(s.english for s in self.segments)

    def as_context(self, limit: int = 60, *, instructions: bool = True) -> str:
        """Render for injection into a study prompt."""
        head = f"### {self.title}"
        if self.he_title:
            head += f" ({self.he_title})"
        head += f" — {self.nusach}"
        lines = [head]
        shown = [s for s in self.segments if instructions or s.kind != "instruction"]
        for seg in shown[:limit]:
            if seg.kind == "instruction":
                note = seg.english or seg.hebrew
                if note:
                    lines.append(f"   [{note}]")
                continue
            if seg.hebrew:
                lines.append(seg.hebrew)
            if seg.english:
                lines.append(f"   {seg.english}")
        if len(shown) > limit:
            lines.append(f"…({len(shown) - limit} more lines not shown)")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["slug"] = self.slug
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Section":
        return cls(
            ref=d.get("ref", ""),
            title=d.get("title", ""),
            he_title=d.get("he_title", ""),
            trail=list(d.get("trail") or []),
            source_key=d.get("source_key", ""),
            nusach=d.get("nusach", ""),
            segments=[Segment(**s) for s in d.get("segments") or []],
        )


class SiddurCorpus:
    """The fetched siddur, loaded from disk.

    Lookup is deliberately forgiving: a user asking RabbAI about "modeh ani"
    or "the amidah" should not have to know Sefaria's ref syntax.
    """

    def __init__(self, sections: list[Section], manifest: dict[str, Any] | None = None):
        self.sections = sections
        self.manifest = manifest or {}
        self._by_ref = {s.ref: s for s in sections}

    # -- construction ------------------------------------------------------

    @classmethod
    def load(cls, cfg: Config | None = None) -> "SiddurCorpus":
        cfg = cfg or default_config
        root = siddur_dir(cfg)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise SiddurNotFetched(
                f"No siddur corpus at {root}. Run: python -m rabbai.siddur fetch"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sections: list[Section] = []
        for src in manifest.get("sources", []):
            path = root / f"{src['key']}.json"
            if not path.exists():
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            sections.extend(Section.from_dict(s) for s in data.get("sections", []))
        return cls(sections, manifest)

    # -- lookup ------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.sections)

    def __iter__(self) -> Iterator[Section]:
        return iter(self.sections)

    @property
    def segment_count(self) -> int:
        return sum(len(s.segments) for s in self.sections)

    def by_ref(self, ref: str) -> Section | None:
        return self._by_ref.get(ref)

    def search(self, query: str, *, limit: int = 10, translated_only: bool = False) -> list[Section]:
        """Rank sections by title match, then by Hebrew/English body match."""
        q = query.strip().lower()
        if not q:
            return []
        q_slug = slugify(q)
        q_bare = strip_niqqud(q)
        alias_fragments = tuple(f.lower() for f in resolve_alias(q))

        scored: list[tuple[int, Section]] = []
        for sec in self.sections:
            if translated_only and not sec.has_english:
                continue
            title = sec.title.lower()
            score = 0
            if title == q:
                score = 100
            elif sec.slug == q_slug:
                score = 95
            elif title.startswith(q):
                score = 80
            elif q in title:
                score = 60
            elif alias_fragments and any(f in title for f in alias_fragments):
                # Just under a literal title hit: the alias is a strong signal,
                # but an exact title match is always the better answer. Earlier
                # fragments are the more specific ones, so they score higher.
                idx = next(i for i, f in enumerate(alias_fragments) if f in title)
                score = 70 - idx
            elif alias_fragments and any(
                f in " ".join(sec.trail).lower() for f in alias_fragments
            ):
                score = 35
            elif q in " ".join(sec.trail).lower():
                score = 30
            else:
                body_he = strip_niqqud(" ".join(s.hebrew for s in sec.segments[:40]))
                body_en = " ".join(s.english for s in sec.segments[:40]).lower()
                if q_bare in body_he or q in body_en:
                    score = 15
            if score:
                # Prefer a translated section at equal relevance — an untranslated
                # hit is a dead end for a learner.
                if sec.has_english:
                    score += 3
                scored.append((score, sec))

        scored.sort(key=lambda p: (-p[0], p[1].title))

        # The weekday and Shabbat Metsudah volumes share most of their morning
        # service, so an unfiltered search returns each prayer twice under an
        # identical title. Keep the first — SOURCES lists weekday first, and it
        # is the right default for a corpus built around daily davening.
        seen: set[tuple[str, str]] = set()
        out: list[Section] = []
        for _, sec in scored:
            key = (sec.title.lower(), sec.source_key.split("_")[0])
            if key in seen:
                continue
            seen.add(key)
            out.append(sec)
            if len(out) >= limit:
                break
        return out

    def find(self, query: str, **kw) -> Section | None:
        hits = self.search(query, limit=1, **kw)
        return hits[0] if hits else None

    def find_nusach(self, query: str, *, limit: int = 6) -> Section | None:
        """Resolve a query, preferring the nusach he actually davens.

        `find` ranks purely on relevance, which usually surfaces the Metsudah
        section because it has the English. For davening that is backwards: the
        Chabad text is the one on his page, and its translation arrives through
        `counterparts`. So a nusach hit wins whenever the query reached one.
        """
        hits = self.search(query, limit=limit)
        if not hits:
            return None
        return next(
            (h for h in hits if h.source_key in _NUSACH_SOURCE_KEYS),
            hits[0],
        )

    def counterparts(self, section: Section) -> list[Section]:
        """Every translated section covering an untranslated one.

        The Chabad book carries the nusach actually davened but almost no
        English; Metsudah carries the English. Pairing them is the whole point
        of holding both.

        `PAIRINGS` is consulted first and is authoritative — including when it
        says a prayer has no Metsudah equivalent. Only unlisted sections fall
        through to the alias-graph heuristic, which exists so that a future
        refetch adding new sections degrades gracefully rather than silently
        dropping them.
        """
        if section.has_english:
            return []

        pinned = PAIRINGS.get(section.ref)
        if pinned is not None:
            return [s for s in (self._by_ref.get(r) for r in pinned) if s]

        guess = self._guess_counterpart(section)
        return [guess] if guess else []

    def counterpart(self, section: Section) -> Section | None:
        """The single best translated section for an untranslated one."""
        matches = self.counterparts(section)
        return matches[0] if matches else None

    def _guess_counterpart(self, section: Section) -> Section | None:
        keys = alias_keys(section.title)
        tokens = _title_tokens(section.title)
        # The service a prayer sits in disambiguates the several Amidahs.
        context = _title_tokens(" ".join(section.trail[:-1]))

        best: tuple[int, Section] | None = None
        for cand in self.sections:
            if cand.source_key == section.source_key or not cand.has_english:
                continue
            score = 0
            shared_keys = keys & alias_keys(cand.title)
            if shared_keys:
                score += 40 + 5 * len(shared_keys)
            shared_tokens = tokens & _title_tokens(cand.title)
            score += 12 * len(shared_tokens)
            if not score:
                continue
            score += 6 * len(context & _title_tokens(" ".join(cand.trail[:-1])))
            if best is None or score > best[0]:
                best = (score, cand)

        return best[1] if best else None

    def translated(self, query: str) -> tuple[Section | None, Section | None]:
        """Resolve a query to (nusach section, translated section).

        Either may be None. When the best hit is already translated it is
        returned as both, since no pairing is needed.
        """
        sec = self.find(query)
        if sec is None:
            return None, None
        if sec.has_english:
            return sec, sec
        return sec, self.counterpart(sec)

    def outline(self) -> list[str]:
        return [f"{' › '.join(s.trail)} ({len(s.segments)} lines)" for s in self.sections]


class SiddurNotFetched(RuntimeError):
    pass


_corpus_cache: SiddurCorpus | None = None
_corpus_lock = threading.Lock()


def corpus(cfg: Config | None = None) -> SiddurCorpus | None:
    """The loaded corpus, or None if it was never fetched.

    ~4.7MB of JSON, so it is loaded once on first use rather than at import.
    Returns None instead of raising because the siddur is an enhancement: a
    RabbAI that has not fetched it should still answer questions about
    Chumash, not refuse to start.
    """
    global _corpus_cache
    if _corpus_cache is None:
        with _corpus_lock:
            if _corpus_cache is None:
                try:
                    _corpus_cache = SiddurCorpus.load(cfg)
                except (SiddurNotFetched, OSError, ValueError):
                    return None
    return _corpus_cache


def reset_corpus_cache() -> None:
    """Drop the cached corpus — call after a re-fetch."""
    global _corpus_cache
    with _corpus_lock:
        _corpus_cache = None


def siddur_dir(cfg: Config | None = None) -> Path:
    cfg = cfg or default_config
    return cfg.db_path.parent / "siddur"


# --------------------------------------------------------------------------
# fetching
# --------------------------------------------------------------------------


_local = threading.local()


def _session() -> requests.Session:
    """One Session per worker thread — Sessions are not safely shared."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        _local.session = s
    return s


class SiddurFetcher:
    def __init__(self, cfg: Config | None = None, *, workers: int = 8):
        self.cfg = cfg or default_config
        self.workers = workers

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = f"{self.cfg.sefaria_base}/{path.lstrip('/')}"
        try:
            resp = _session().get(url, params=params or {}, timeout=60)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise SefariaError(f"Sefaria request failed ({url}): {exc}") from exc
        except ValueError as exc:
            raise SefariaError(f"Sefaria returned non-JSON from {url}") from exc

    # -- index walking -----------------------------------------------------

    def node_refs(self, book: str) -> list[tuple[list[str], str]]:
        """Every leaf node of a book, as (trail, he_trail_title)."""
        idx = self._get(f"v2/index/{requests.utils.quote(book.replace(' ', '_'))}")
        schema = idx.get("schema") or {}

        def walk(node: dict, trail: list[str], he_trail: list[str]):
            title = node.get("title") or node.get("sharedTitle") or ""
            he_title = node.get("heTitle") or ""
            t = trail + ([title] if title else [])
            h = he_trail + ([he_title] if he_title else [])
            kids = node.get("nodes")
            if kids:
                for k in kids:
                    yield from walk(k, t, h)
            else:
                yield t, (h[-1] if h else "")

        return list(walk(schema, [], []))

    # -- text --------------------------------------------------------------

    def _raw_segments(self, ref: str, lang: str, version: str | None) -> list[str]:
        spec = f"{lang}|{version}" if version else lang
        try:
            data = self._get(
                f"v3/texts/{requests.utils.quote(ref)}", {"version": spec}
            )
        except SefariaError:
            return []
        versions = data.get("versions") or []
        if not versions:
            return []
        text = versions[0].get("text")
        if isinstance(text, str):
            return [text]
        if isinstance(text, list):
            out: list[str] = []
            for item in text:
                if isinstance(item, list):
                    out.extend(str(x) for x in item)
                else:
                    out.append(str(item))
            return out
        return []

    def section(self, source: Source, trail: list[str], he_title: str) -> Section:
        ref = ", ".join(trail)
        raw_he = self._raw_segments(ref, "hebrew", source.he_version)
        raw_en = (
            self._raw_segments(ref, "english", source.en_version)
            if source.role == "translation" or source.en_version is None
            else []
        )

        # Pad to the longer list so index alignment survives a ragged source.
        n = max(len(raw_he), len(raw_en))
        segments: list[Segment] = []
        for i in range(n):
            rhe = raw_he[i] if i < len(raw_he) else ""
            ren = raw_en[i] if i < len(raw_en) else ""
            kind = "instruction" if (is_instruction(rhe) or is_instruction(ren)) else "text"
            he, en = strip_html(rhe), strip_html(ren)
            if not he and not en:
                continue
            segments.append(Segment(hebrew=he, english=en, kind=kind))

        return Section(
            ref=ref,
            title=trail[-1] if trail else source.book,
            he_title=he_title,
            trail=trail,
            source_key=source.key,
            nusach=source.nusach,
            segments=segments,
        )

    def fetch_source(self, source: Source, *, progress=None) -> list[Section]:
        nodes = self.node_refs(source.book)
        done = 0
        lock = threading.Lock()

        def one(item):
            nonlocal done
            trail, he_title = item
            sec = self.section(source, trail, he_title)
            with lock:
                done += 1
                if progress:
                    progress(source, done, len(nodes), sec)
            return sec

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            sections = list(ex.map(one, nodes))
        return [s for s in sections if s.segments]


def fetch_all(cfg: Config | None = None, *, workers: int = 8, progress=None) -> dict[str, Any]:
    """Fetch every source and write the corpus to disk. Returns the manifest."""
    cfg = cfg or default_config
    out = siddur_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)

    fetcher = SiddurFetcher(cfg, workers=workers)
    manifest_sources = []

    for source in SOURCES:
        sections = fetcher.fetch_source(source, progress=progress)
        payload = {
            "key": source.key,
            "book": source.book,
            "nusach": source.nusach,
            "role": source.role,
            "license": source.license,
            "attribution": source.attribution,
            "he_version": source.he_version,
            "en_version": source.en_version,
            "sections": [s.to_dict() for s in sections],
        }
        (out / f"{source.key}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        manifest_sources.append(
            {
                "key": source.key,
                "book": source.book,
                "nusach": source.nusach,
                "role": source.role,
                "license": source.license,
                "attribution": source.attribution,
                "sections": len(sections),
                "segments": sum(len(s.segments) for s in sections),
                "translated_segments": sum(
                    1 for s in sections for g in s.segments if g.english
                ),
            }
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "provider": "Sefaria (https://www.sefaria.org)",
        "note": (
            "Nusach Ari (Tehillat Hashem) Hebrew from the Chabad siddur; English "
            "from the Metsudah Linear Siddur (Nusach Sefard), phrase-aligned. "
            "The Kehot/Mangel translation is copyrighted and is not included."
        ),
        "attribution": ATTRIBUTION,
        "sources": manifest_sources,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return manifest


# --------------------------------------------------------------------------
# CLI:  python -m rabbai.siddur fetch | search <q> | show <q> | outline
# --------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="rabbai.siddur", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download the siddur corpus from Sefaria")
    f.add_argument("--workers", type=int, default=8)

    s = sub.add_parser("search", help="find a prayer by name or text")
    s.add_argument("query", nargs="+")
    s.add_argument("--translated-only", action="store_true")

    sh = sub.add_parser("show", help="print a prayer, Hebrew + English")
    sh.add_argument("query", nargs="+")
    sh.add_argument("--limit", type=int, default=60)

    sub.add_parser("outline", help="print the corpus table of contents")
    sub.add_parser("stats", help="print corpus coverage")
    sub.add_parser("pairs", help="show how each Chabad section maps to its translation")

    args = p.parse_args(argv)

    if args.cmd == "fetch":
        def progress(source, done, total, sec):
            bar = f"[{done:>3}/{total}]"
            en = "en" if sec.has_english else "--"
            print(f"  {bar} {source.key:<18} {en} {len(sec.segments):>5} lines  {sec.title}")

        print("Fetching siddur corpus from Sefaria…\n")
        manifest = fetch_all(workers=args.workers, progress=progress)
        print("\nDone.")
        for src in manifest["sources"]:
            print(
                f"  {src['key']:<18} {src['sections']:>4} sections  "
                f"{src['segments']:>6} lines  {src['translated_segments']:>6} translated"
                f"  [{src['license']}]"
            )
        print(f"\nWritten to {siddur_dir()}")
        return 0

    try:
        corpus = SiddurCorpus.load()
    except SiddurNotFetched as exc:
        print(exc)
        return 1

    if args.cmd == "stats":
        print(f"{len(corpus)} sections · {corpus.segment_count} lines")
        for src in corpus.manifest.get("sources", []):
            print(
                f"  {src['book']:<32} {src['segments']:>6} lines, "
                f"{src['translated_segments']:>6} translated  [{src['license']}]"
            )
        print("\nAttribution:")
        for line in corpus.manifest.get("attribution", []):
            print(f"  · {line}")
        return 0

    if args.cmd == "outline":
        for line in corpus.outline():
            print(line)
        return 0

    query = " ".join(args.query)

    if args.cmd == "search":
        hits = corpus.search(query, translated_only=args.translated_only)
        if not hits:
            print(f"No match for {query!r}")
            return 1
        for sec in hits:
            mark = "EN" if sec.has_english else "--"
            print(f"  [{mark}] {sec.ref}  ({len(sec.segments)} lines)")
        return 0

    if args.cmd == "show":
        sec = corpus.find(query)
        if not sec:
            print(f"No match for {query!r}")
            return 1
        print(sec.as_context(limit=args.limit))
        for match in corpus.counterparts(sec):
            print()
            print(f"--- translation: {match.ref}")
            print(match.as_context(limit=args.limit))
        if not sec.has_english and not corpus.counterparts(sec):
            print()
            print("(no freely-licensed English translation available for this section)")
        return 0

    if args.cmd == "pairs":
        chabad = [s for s in corpus if s.source_key == "chabad_weekday"]
        for s in chabad:
            if s.has_english:
                continue
            matches = corpus.counterparts(s)
            label = ", ".join(m.title for m in matches) or "— none —"
            print(f"  {s.title:<36} → {label}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
