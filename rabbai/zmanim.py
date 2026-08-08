"""Shabbat times, from Hebcal.

One endpoint carries all of it:

    GET /shabbat?cfg=json&geonameid=…&M=on

which returns candle lighting, havdalah, the week's parasha with its leyning,
and any special-Shabbat notes. Sefaria is still the source for the text of the
parasha (see `sefaria.py`); Hebcal is the source for *when*, because it knows
the location and Sefaria does not.

The answer changes once a week, so it is cached on disk and only refetched
once the cached havdalah is behind us — a cold launch on a plane still shows
the right times for the Shabbat it was last online for.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

from .config import Config, config as default_config


class ZmanimError(RuntimeError):
    pass


def _fmt_time(when: datetime | None) -> str:
    """7:46 pm — lowercase meridiem, no leading zero."""
    if when is None:
        return ""
    hour = when.hour % 12 or 12
    return f"{hour}:{when.minute:02d} {'am' if when.hour < 12 else 'pm'}"


@dataclass
class Shabbat:
    """One Shabbat: when it starts, when it ends, and what is read on it."""

    location: str = ""
    parasha: str = ""
    parasha_he: str = ""
    hdate: str = ""
    torah: str = ""
    haftarah: str = ""
    candles: datetime | None = None
    havdalah: datetime | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def candles_text(self) -> str:
        return _fmt_time(self.candles)

    @property
    def havdalah_text(self) -> str:
        return _fmt_time(self.havdalah)

    def is_over(self, now: datetime | None = None) -> bool:
        """True once havdalah has passed — the cue to refetch."""
        if self.havdalah is None:
            return True
        now = now or datetime.now(self.havdalah.tzinfo)
        return now >= self.havdalah

    def phase(self, now: datetime | None = None) -> str:
        """Where we are relative to this Shabbat: before, during, or after."""
        if self.candles is None or self.havdalah is None:
            return "unknown"
        now = now or datetime.now(self.candles.tzinfo)
        if now < self.candles:
            return "before"
        if now < self.havdalah:
            return "during"
        return "after"

    def countdown(self, now: datetime | None = None) -> str:
        """A human phrase for how far off Shabbat is.

        Deliberately coarse. "in 4 days" is the useful fact on a Tuesday; the
        hour only starts to matter on Friday.
        """
        if self.candles is None:
            return ""
        now = now or datetime.now(self.candles.tzinfo)
        phase = self.phase(now)

        if phase == "during":
            left = self.havdalah - now
            hours = int(left.total_seconds() // 3600)
            if hours >= 2:
                return f"ends in {hours} hours"
            minutes = max(1, int(left.total_seconds() // 60))
            return f"ends in {minutes} min"
        if phase == "after":
            return ""

        ahead = self.candles - now
        # Compare calendar days, not elapsed hours: at 11pm Thursday, candles
        # are 20 hours away but the honest answer is "tomorrow".
        days = (self.candles.date() - now.date()).days
        if days >= 2:
            return f"in {days} days"
        if days == 1:
            return "tomorrow"
        hours = int(ahead.total_seconds() // 3600)
        if hours >= 2:
            return f"in {hours} hours"
        minutes = max(1, int(ahead.total_seconds() // 60))
        return f"in {minutes} min"

    @property
    def is_empty(self) -> bool:
        return self.candles is None and self.havdalah is None


def _parse_when(raw: str) -> datetime | None:
    try:
        return datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None


#: Categories that are worth a line on the launch screen. Hebcal emits a long
#: tail of them; most are noise next to "when does it start".
_NOTE_CATEGORIES = {"holiday", "mevarchim", "roshchodesh"}


def parse(payload: dict[str, Any]) -> Shabbat:
    """Turn a Hebcal /shabbat response into a `Shabbat`."""
    out = Shabbat(location=(payload.get("location") or {}).get("title", ""))

    for item in payload.get("items") or []:
        category = item.get("category", "")

        if category == "candles":
            out.candles = _parse_when(item.get("date", ""))

        elif category == "havdalah":
            out.havdalah = _parse_when(item.get("date", ""))

        elif category == "parashat":
            out.parasha = item.get("title", "")
            out.parasha_he = item.get("hebrew", "")
            out.hdate = item.get("hdate", "")
            leyning = item.get("leyning") or {}
            out.torah = leyning.get("torah", "")
            out.haftarah = leyning.get("haftarah", "")

        elif category in _NOTE_CATEGORIES:
            title = item.get("title", "")
            if title and title not in out.notes:
                out.notes.append(title)

    return out


class ZmanimClient:
    def __init__(self, cfg: Config | None = None, session: requests.Session | None = None):
        self.cfg = cfg or default_config
        self.session = session or requests.Session()

    # -- cache -------------------------------------------------------------

    @property
    def cache_path(self) -> Path:
        return self.cfg.cache_dir / f"hebcal-shabbat-{self.cfg.geonameid}.json"

    def _read_cache(self) -> dict[str, Any] | None:
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        # A cache older than a fortnight is stale even if its havdalah somehow
        # still parses as future — refetch rather than trust it.
        fetched = raw.get("_fetched_at", 0)
        if time.time() - fetched > 14 * 86400:
            return None
        return raw

    def _write_cache(self, payload: dict[str, Any]) -> None:
        payload = dict(payload, _fetched_at=time.time())
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass  # a cache that cannot be written is not an error worth raising

    # -- fetch -------------------------------------------------------------

    def _fetch(self) -> dict[str, Any]:
        params = {
            "cfg": "json",
            "geonameid": str(self.cfg.geonameid),
            "M": "on" if self.cfg.havdalah_minutes == 0 else "off",
            "b": str(self.cfg.candle_minutes),
            "lg": "s",
        }
        if self.cfg.havdalah_minutes:
            params["m"] = str(self.cfg.havdalah_minutes)
        url = f"{self.cfg.hebcal_base}/shabbat"
        try:
            resp = self.session.get(url, params=params, timeout=20)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            raise ZmanimError(f"Hebcal request failed ({url}): {exc}") from exc
        except ValueError as exc:
            raise ZmanimError(f"Hebcal returned non-JSON from {url}") from exc

    def shabbat(self, *, refresh: bool = False) -> Shabbat:
        """The upcoming Shabbat, from cache when the cache is still valid."""
        if not refresh:
            cached = self._read_cache()
            if cached:
                parsed = parse(cached)
                if not parsed.is_over():
                    return parsed

        payload = self._fetch()
        self._write_cache(payload)
        return parse(payload)


zmanim = ZmanimClient()


if __name__ == "__main__":  # pragma: no cover — manual check
    s = zmanim.shabbat()
    print(f"{s.parasha} ({s.parasha_he}) — {s.hdate}")
    print(f"{s.location}: candles {s.candles_text}, havdalah {s.havdalah_text}")
    print(f"{s.torah} · Haftarah {s.haftarah}")
    print(s.countdown() or "shabbat has ended")
