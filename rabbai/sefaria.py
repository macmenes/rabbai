"""Sefaria API client (v3 texts + calendars).

Verified against the live API. Two endpoints carry the weight:

  GET /api/calendars?timezone=…   -> this week's parsha, daf, etc.
  GET /api/v3/texts/{ref}?version=…  -> Hebrew and English for a reference

v3 returns a `versions` array rather than v1's flat `text`/`he` keys, and each
version's `text` may be a string, a list of strings, or a nested list (chapters
of verses). `_flatten` handles all three.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Config, config as default_config


class SefariaError(RuntimeError):
    pass


_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"[ \t]{2,}")
# Sefaria attaches translator footnotes inline. They are noise in a study
# prompt and, worse, they splice into the surrounding sentence when the tags
# are stripped — so drop them whole rather than unwrapping them.
_FOOTNOTE_RE = re.compile(
    r"<sup[^>]*class=\"footnote-marker\"[^>]*>.*?</sup>"
    r"|<i[^>]*class=\"footnote\"[^>]*>.*?</i>",
    re.IGNORECASE | re.DOTALL,
)


def strip_html(text: str) -> str:
    """Flatten Sefaria's inline markup to plain text."""
    if not text:
        return ""
    cleaned = _FOOTNOTE_RE.sub("", text)
    # Block-level tags imply a word boundary; inline ones do not, but leaving a
    # space and collapsing afterwards is safer than gluing words together.
    cleaned = re.sub(r"<(br|/p|/div|/li)[^>]*>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = _TAG_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _flatten(value: Any) -> list[str]:
    """Normalize Sefaria's string | list | nested-list text shapes."""
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = strip_html(value)
        return [cleaned] if cleaned else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            out.extend(_flatten(item))
        return out
    return []


@dataclass
class Passage:
    ref: str
    hebrew: list[str] = field(default_factory=list)
    english: list[str] = field(default_factory=list)
    he_ref: str = ""

    def as_context(self, limit: int = 40) -> str:
        """Render for injection into a system prompt."""
        lines = [f"### {self.ref}" + (f" ({self.he_ref})" if self.he_ref else "")]
        pairs = list(zip(self.hebrew, self.english))
        if not pairs:
            pairs = [(h, "") for h in self.hebrew] or [("", e) for e in self.english]
        for i, (he, en) in enumerate(pairs[:limit], start=1):
            if he:
                lines.append(f"{i}. {he}")
            if en:
                lines.append(f"   {en}")
        if len(pairs) > limit:
            lines.append(f"…({len(pairs) - limit} more verses not shown)")
        return "\n".join(lines)

    @property
    def is_empty(self) -> bool:
        return not self.hebrew and not self.english


@dataclass
class Parsha:
    name: str
    he_name: str
    ref: str
    aliyot: list[str] = field(default_factory=list)
    haftarah: str = ""


class SefariaClient:
    def __init__(self, cfg: Config | None = None, session: requests.Session | None = None):
        self.cfg = cfg or default_config
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.cfg.sefaria_base}/{path.lstrip('/')}"
        try:
            resp = self.session.get(url, params=params or {}, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise SefariaError(f"Sefaria request failed ({url}): {exc}") from exc
        except ValueError as exc:
            raise SefariaError(f"Sefaria returned non-JSON from {url}") from exc

    # -- calendars ---------------------------------------------------------

    def parsha(self) -> Parsha:
        """This week's Parashat Hashavua."""
        data = self._get("calendars", {"timezone": self.cfg.timezone})
        items = data.get("calendar_items") or []

        parsha_item = next(
            (i for i in items if (i.get("title") or {}).get("en") == "Parashat Hashavua"),
            None,
        )
        if not parsha_item:
            raise SefariaError("Sefaria calendar returned no Parashat Hashavua")

        haftarah_item = next(
            (i for i in items if "Haftarah" in ((i.get("title") or {}).get("en") or "")),
            None,
        )

        return Parsha(
            name=(parsha_item.get("displayValue") or {}).get("en", ""),
            he_name=(parsha_item.get("displayValue") or {}).get("he", ""),
            ref=parsha_item.get("ref", ""),
            aliyot=(parsha_item.get("extraDetails") or {}).get("aliyot", []) or [],
            haftarah=(haftarah_item or {}).get("ref", ""),
        )

    def calendar(self) -> list[dict[str, str]]:
        """The full daily-learning calendar, flattened for display."""
        data = self._get("calendars", {"timezone": self.cfg.timezone})
        out = []
        for item in data.get("calendar_items") or []:
            out.append(
                {
                    "title": (item.get("title") or {}).get("en", ""),
                    "value": (item.get("displayValue") or {}).get("en", ""),
                    "he_value": (item.get("displayValue") or {}).get("he", ""),
                    "ref": item.get("ref", ""),
                    "category": item.get("category", ""),
                }
            )
        return [o for o in out if o["title"]]

    # -- texts -------------------------------------------------------------

    def text(self, ref: str, *, english_version: str = "english") -> Passage:
        """Fetch Hebrew + English for a reference like 'Deuteronomy 11:26-12:10'."""
        if not ref or not ref.strip():
            raise SefariaError("Empty reference")

        hebrew = self._version_text(ref, "hebrew")
        english = self._version_text(ref, english_version)
        he_ref = ""

        try:
            meta = self._get(f"v3/texts/{requests.utils.quote(ref)}", {"version": "hebrew"})
            he_ref = meta.get("heRef", "") or ""
        except SefariaError:
            pass

        return Passage(ref=ref, hebrew=hebrew, english=english, he_ref=he_ref)

    def _version_text(self, ref: str, version: str) -> list[str]:
        try:
            data = self._get(
                f"v3/texts/{requests.utils.quote(ref)}", {"version": version}
            )
        except SefariaError:
            return []
        versions = data.get("versions") or []
        if not versions:
            return []
        return _flatten(versions[0].get("text"))

    def rashi_on(self, ref: str) -> Passage:
        """Rashi's commentary on a reference."""
        return self.text(f"Rashi on {ref}")

    # -- search ------------------------------------------------------------

    def search(self, query: str, *, limit: int = 12) -> list[dict[str, str]]:
        """Full-text search across Sefaria's library.

        This exists because title lookup is not how liturgy is findable. Ana
        BeKoach is filed as "Siddur Edot HaMizrach, Weekday Shacharit, Incense
        Offering 10" — no one guesses that ref, and `/api/name/Ana BeKoach`
        returns nothing. Searching its opening words finds it in both nusachim
        plus the Arizal's kavanot on it.

        Results carry the matched text itself, vocalized, so a caller can
        quote from them without a second round trip.
        """
        if not query or not query.strip():
            return []

        url = f"{self.cfg.sefaria_base}/search-wrapper"
        try:
            resp = self.session.post(
                url, json={"query": query, "type": "text", "size": limit}, timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as exc:
            raise SefariaError(f"Sefaria search failed ({url}): {exc}") from exc
        except ValueError as exc:
            raise SefariaError(f"Sefaria search returned non-JSON") from exc

        out: list[dict[str, str]] = []
        for hit in (data.get("hits") or {}).get("hits") or []:
            # `_id` is "<ref> (<version> [<lang>])" — the ref is what we want.
            raw_id = hit.get("_id") or ""
            ref = raw_id.split(" (")[0].strip()
            if not ref:
                continue
            snippets = (hit.get("highlight") or {}).get("exact") or []
            text = strip_html(" ".join(snippets)).replace("<b>", "").replace("</b>", "")
            out.append({
                "ref": ref,
                "work": ref.split(",")[0].strip(),
                "text": text,
                "version": raw_id[len(ref):].strip(" ()"),
            })
        return out

    def links(self, ref: str, *, categories: tuple[str, ...] = ("Commentary",)) -> list[dict]:
        """Related sources for a reference (commentaries by default)."""
        try:
            data = self._get(f"links/{requests.utils.quote(ref)}")
        except SefariaError:
            return []
        if not isinstance(data, list):
            return []
        out = []
        for link in data:
            if categories and link.get("category") not in categories:
                continue
            out.append(
                {
                    "ref": link.get("ref", ""),
                    "collection": link.get("collectiveTitle", {}).get("en", ""),
                    "category": link.get("category", ""),
                }
            )
        return out


sefaria = SefariaClient()
