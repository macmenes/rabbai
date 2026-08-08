"""Shabbat times.

Parsing is tested against a captured Hebcal response; the clock-dependent
behaviour is tested by passing `now` explicitly rather than by freezing time,
so the tests say out loud which moment they mean.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from rabbai import zmanim
from rabbai.zmanim import Shabbat, ZmanimClient, ZmanimError, parse

EDT = timezone(timedelta(hours=-4))

#: A real /shabbat response, trimmed to the fields the parser reads.
PAYLOAD = {
    "title": "Hebcal New York City August 2026",
    "location": {"title": "New York City, New York, USA", "tzid": "America/New_York"},
    "items": [
        {
            "title": "Candle lighting: 7:46pm",
            "date": "2026-08-07T19:46:00-04:00",
            "category": "candles",
        },
        {
            "title": "Parashat Re'eh",
            "date": "2026-08-08",
            "hdate": "25 Av 5786",
            "category": "parashat",
            "hebrew": "פרשת ראה",
            "leyning": {
                "torah": "Deuteronomy 11:26-16:17",
                "haftarah": "Isaiah 54:11-55:5",
                "1": "Deuteronomy 11:26-12:10",
            },
        },
        {
            "title": "Mevarchim Chodesh Elul",
            "category": "mevarchim",
            "hebrew": "מברכים חודש אלול",
        },
        {
            "title": "Havdalah: 8:48pm",
            "date": "2026-08-08T20:48:00-04:00",
            "category": "havdalah",
        },
    ],
}

CANDLES = datetime(2026, 8, 7, 19, 46, tzinfo=EDT)
HAVDALAH = datetime(2026, 8, 8, 20, 48, tzinfo=EDT)


@pytest.fixture
def shabbat():
    return parse(PAYLOAD)


class TestParse:
    def test_times(self, shabbat):
        assert shabbat.candles == CANDLES
        assert shabbat.havdalah == HAVDALAH

    def test_parasha(self, shabbat):
        assert shabbat.parasha == "Parashat Re'eh"
        assert shabbat.parasha_he == "פרשת ראה"
        assert shabbat.hdate == "25 Av 5786"

    def test_leyning(self, shabbat):
        assert shabbat.torah == "Deuteronomy 11:26-16:17"
        assert shabbat.haftarah == "Isaiah 54:11-55:5"

    def test_location(self, shabbat):
        assert shabbat.location == "New York City, New York, USA"

    def test_special_shabbat_is_kept_as_a_note(self, shabbat):
        assert shabbat.notes == ["Mevarchim Chodesh Elul"]

    def test_aliyot_are_not_kept(self, shabbat):
        """The launch screen shows the range, not the seven readings."""
        assert "11:26-12:10" not in shabbat.torah

    def test_empty_payload_is_survivable(self):
        blank = parse({})
        assert blank.is_empty
        assert blank.candles_text == ""
        assert blank.countdown() == ""

    def test_unparseable_date_does_not_raise(self):
        out = parse({"items": [{"category": "candles", "date": "not a date"}]})
        assert out.candles is None


class TestFormatting:
    def test_times_read_as_a_clock(self, shabbat):
        assert shabbat.candles_text == "7:46 pm"
        assert shabbat.havdalah_text == "8:48 pm"

    @pytest.mark.parametrize(
        "hour,minute,expected",
        [
            (0, 5, "12:05 am"),
            (9, 0, "9:00 am"),
            (12, 30, "12:30 pm"),
            (13, 7, "1:07 pm"),
            (23, 59, "11:59 pm"),
        ],
    )
    def test_midnight_and_noon_do_not_become_zero(self, hour, minute, expected):
        when = datetime(2026, 8, 7, hour, minute, tzinfo=EDT)
        assert zmanim._fmt_time(when) == expected


class TestPhase:
    def test_before(self, shabbat):
        assert shabbat.phase(CANDLES - timedelta(days=2)) == "before"

    def test_during(self, shabbat):
        assert shabbat.phase(CANDLES + timedelta(hours=3)) == "during"

    def test_after(self, shabbat):
        assert shabbat.phase(HAVDALAH + timedelta(minutes=1)) == "after"

    def test_candle_lighting_itself_counts_as_shabbat(self, shabbat):
        assert shabbat.phase(CANDLES) == "during"

    def test_is_over_only_after_havdalah(self, shabbat):
        assert not shabbat.is_over(HAVDALAH - timedelta(minutes=1))
        assert shabbat.is_over(HAVDALAH)


class TestCountdown:
    def test_days_out(self, shabbat):
        assert shabbat.countdown(datetime(2026, 8, 3, 12, 0, tzinfo=EDT)) == "in 4 days"

    def test_the_day_before_says_tomorrow(self, shabbat):
        assert shabbat.countdown(datetime(2026, 8, 6, 9, 0, tzinfo=EDT)) == "tomorrow"

    def test_late_the_night_before_still_says_tomorrow(self, shabbat):
        """20 hours away, but the honest word on Thursday night is tomorrow."""
        assert shabbat.countdown(datetime(2026, 8, 6, 23, 30, tzinfo=EDT)) == "tomorrow"

    def test_same_day_counts_in_hours(self, shabbat):
        assert shabbat.countdown(datetime(2026, 8, 7, 15, 0, tzinfo=EDT)) == "in 4 hours"

    def test_the_last_hour_counts_in_minutes(self, shabbat):
        assert shabbat.countdown(datetime(2026, 8, 7, 19, 16, tzinfo=EDT)) == "in 30 min"

    def test_during_shabbat_counts_down_to_havdalah(self, shabbat):
        assert shabbat.countdown(datetime(2026, 8, 8, 15, 48, tzinfo=EDT)) == "ends in 5 hours"

    def test_after_havdalah_says_nothing(self, shabbat):
        assert shabbat.countdown(HAVDALAH + timedelta(hours=1)) == ""

    def test_no_times_says_nothing(self):
        assert Shabbat().countdown() == ""


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return FakeResponse(self.payload)


class Boom(FakeSession):
    def get(self, url, params=None, timeout=None):
        import requests

        raise requests.RequestException("offline")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from rabbai.config import Config

    cfg = Config()
    cfg.cache_dir = tmp_path / "cache"
    session = FakeSession(PAYLOAD)
    return ZmanimClient(cfg=cfg, session=session), session, cfg


class TestClient:
    def test_fetches_and_parses(self, client):
        c, session, _ = client
        out = c.shabbat()
        assert out.parasha == "Parashat Re'eh"
        assert len(session.calls) == 1

    def test_candle_minutes_are_sent(self, client):
        c, session, cfg = client
        cfg.candle_minutes = 40
        c.shabbat()
        assert session.calls[0][1]["b"] == "40"

    def test_a_custom_havdalah_switches_off_the_stars_rule(self, client):
        c, session, cfg = client
        cfg.havdalah_minutes = 72
        c.shabbat()
        params = session.calls[0][1]
        assert params["m"] == "72" and params["M"] == "off"

    def test_the_default_havdalah_uses_the_stars_rule(self, client):
        c, session, _ = client
        c.shabbat()
        params = session.calls[0][1]
        assert params["M"] == "on" and "m" not in params

    def test_the_answer_is_cached_on_disk(self, client):
        c, session, _ = client
        c.shabbat()
        assert c.cache_path.exists()
        assert "_fetched_at" in json.loads(c.cache_path.read_text())

    def test_refresh_ignores_the_cache(self, client):
        c, session, _ = client
        c.shabbat()
        c.shabbat(refresh=True)
        assert len(session.calls) == 2

    def test_a_stale_cache_is_refetched(self, client, monkeypatch):
        """A cache whose havdalah has passed is last week's answer."""
        c, session, _ = client
        c.shabbat()
        monkeypatch.setattr(
            zmanim.Shabbat, "is_over", lambda self, now=None: True
        )
        c.shabbat()
        assert len(session.calls) == 2

    def test_an_unreadable_cache_is_not_fatal(self, client):
        c, session, _ = client
        c.cache_path.parent.mkdir(parents=True, exist_ok=True)
        c.cache_path.write_text("{ this is not json")
        assert c.shabbat().parasha == "Parashat Re'eh"

    def test_network_failure_raises_zmanim_error(self, tmp_path):
        from rabbai.config import Config

        cfg = Config()
        cfg.cache_dir = tmp_path / "cache"
        c = ZmanimClient(cfg=cfg, session=Boom(PAYLOAD))
        with pytest.raises(ZmanimError):
            c.shabbat()
