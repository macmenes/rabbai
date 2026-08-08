"""LLM client tests — all offline, against recorded response shapes."""

import json

import pytest

from rabbai.config import Config
from rabbai.llm import (SIDDUR_CONTENTS, SIDDUR_INDEX, Completion, Energy,
                          LLMError, NeuralWattClient, siddur_lookup,
                          siddur_page_images)


class FakeResponse:
    def __init__(self, payload=None, status=200, lines=None, text=""):
        self._payload = payload
        self.status_code = status
        self._lines = lines or []
        self.text = text or json.dumps(payload or {})

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.response


@pytest.fixture
def cfg():
    return Config(api_key="test-key", base_url="https://example.test/v1")


class TestComplete:
    def test_parses_content_and_energy(self, cfg):
        payload = {
            "model": "glm-5.2-short-fast",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "OK", "reasoning": None},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 17, "completion_tokens": 3},
            "energy": {"energy_joules": 0.85, "carbon_g_co2eq": 0.0001},
        }
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(payload)))
        result = client.complete([{"role": "user", "content": "hi"}], tier="ops")

        assert result.content == "OK"
        assert result.reasoning == ""
        assert result.prompt_tokens == 17
        assert result.energy.joules == 0.85
        assert not result.truncated

    def test_null_content_when_reasoning_ate_the_budget(self, cfg):
        """The real failure mode: content is null, finish_reason is 'length'."""
        payload = {
            "model": "glm-5.2",
            "choices": [
                {
                    "message": {"content": None, "reasoning": "The user is asking..."},
                    "finish_reason": "length",
                }
            ],
            "usage": {"prompt_tokens": 17, "completion_tokens": 20},
        }
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(payload)))
        result = client.complete([{"role": "user", "content": "hi"}], tier="deep")

        assert result.content == ""            # must not crash on None
        assert result.reasoning.startswith("The user is asking")
        assert result.truncated is True

    def test_http_error_raises(self, cfg):
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(status=401, text="nope")))
        with pytest.raises(LLMError, match="401"):
            client.complete([{"role": "user", "content": "hi"}])

    def test_missing_api_key_raises(self):
        client = NeuralWattClient(Config(api_key=""), FakeSession(FakeResponse({})))
        with pytest.raises(LLMError, match="NEURALWATT_API_KEY"):
            client.complete([{"role": "user", "content": "hi"}])

    def test_system_prompt_is_first_message(self, cfg):
        payload = {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {},
        }
        session = FakeSession(FakeResponse(payload))
        NeuralWattClient(cfg, session).complete(
            [{"role": "user", "content": "hi"}], system="SYSTEM"
        )
        sent = session.calls[0][1]["json"]["messages"]
        assert sent[0] == {"role": "system", "content": "SYSTEM"}
        assert sent[1]["role"] == "user"

    def test_tier_selects_model(self, cfg):
        payload = {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}
        session = FakeSession(FakeResponse(payload))
        client = NeuralWattClient(cfg, session)

        client.complete([{"role": "user", "content": "hi"}], tier="deep")
        assert session.calls[-1][1]["json"]["model"] == cfg.model_deep

        client.complete([{"role": "user", "content": "hi"}], tier="ops")
        assert session.calls[-1][1]["json"]["model"] == cfg.model_ops


class TestStream:
    def _frames(self):
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"reasoning": "think"}}]},
            {"choices": [{"delta": {"reasoning": "ing"}}]},
            {"choices": [{"delta": {"content": "Hello"}}]},
            {"choices": [{"delta": {"content": " world"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 5, "completion_tokens": 2},
             "model": "glm-5.2"},
        ]
        lines = [f"data: {json.dumps(c)}" for c in chunks]
        lines += ["", "data: [DONE]"]
        return lines

    def test_separates_reasoning_from_content(self, cfg):
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(lines=self._frames())))
        events = list(client.stream([{"role": "user", "content": "hi"}]))

        reasoning = "".join(e["text"] for e in events if e["type"] == "reasoning")
        content = "".join(e["text"] for e in events if e["type"] == "content")

        assert reasoning == "thinking"
        assert content == "Hello world"

    def test_emits_done_with_usage(self, cfg):
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(lines=self._frames())))
        done = [e for e in client.stream([{"role": "user", "content": "hi"}])
                if e["type"] == "done"]
        assert len(done) == 1
        assert done[0]["usage"]["completion_tokens"] == 2
        assert done[0]["finish_reason"] == "stop"

    def test_survives_malformed_frames(self, cfg):
        lines = ["data: {not json", ": keepalive", "", "data: [DONE]"]
        client = NeuralWattClient(cfg, FakeSession(FakeResponse(lines=lines)))
        events = list(client.stream([{"role": "user", "content": "hi"}]))
        assert events[-1]["type"] == "done"


class TestEnergy:
    def test_from_empty_payload(self):
        assert Energy.from_payload(None).joules == 0.0

    def test_round_trips_to_dict(self):
        e = Energy.from_payload({"energy_joules": 2.22, "avg_power_watts": 4146.5})
        assert e.as_dict()["joules"] == 2.22
        assert e.as_dict()["avg_watts"] == 4146.5


def test_completion_truncated_property():
    assert Completion(content="", finish_reason="length").truncated
    assert not Completion(content="x", finish_reason="stop").truncated


class TestTiers:
    """Three tiers, one router: deep, ops, and the model that has eyes."""

    def test_vision_tier_picks_the_vision_model(self):
        cfg = Config(api_key="k", model_deep="glm-5.2", vision_model="kimi-k3-fast")
        assert cfg.model_for("vision") == "kimi-k3-fast"
        assert cfg.model_for("deep") == "glm-5.2"

    def test_vision_falls_back_to_deep_when_unconfigured(self):
        """So a stray tier can never resolve to the empty string as a model."""
        cfg = Config(api_key="k", model_deep="glm-5.2", vision_model="")
        assert cfg.model_for("vision") == "glm-5.2"

    def test_vision_has_its_own_budget(self):
        cfg = Config(api_key="k", max_tokens_deep=16000, max_tokens_vision=4000)
        assert cfg.max_tokens_for("vision") == 4000
        assert cfg.max_tokens_for("deep") == 16000

    def test_the_body_carries_the_vision_model(self):
        cfg = Config(api_key="k", vision_model="kimi-k3-fast")
        client = NeuralWattClient(cfg, FakeSession(FakeResponse()))
        body = client._body("vision", "", [{"role": "user", "content": "hi"}],
                            False, None, None)
        assert body["model"] == "kimi-k3-fast"
        assert body["max_tokens"] == cfg.max_tokens_vision


class TestThinkingSetting:
    @pytest.mark.parametrize("raw,expected", [
        ("line", "line"), ("off", "off"), ("full", "full"),
        ("OFF", "off"), ("none", "off"), ("verbose", "full"),
        ("nonsense", "line"), ("", "line"),
    ])
    def test_parsed(self, monkeypatch, raw, expected):
        monkeypatch.setenv("RABBAI_THINKING", raw)
        assert Config().thinking == expected

    def test_defaults_to_a_single_line(self, monkeypatch):
        monkeypatch.delenv("RABBAI_THINKING", raising=False)
        assert Config().thinking == "line"


class TestSiddurIndex:
    """Where each prayer is in the Siddur Tehillat Hashem.

    Every number here comes from the book's own table of contents, and the
    ones asserted below were held against the scanned pages themselves. The
    table this replaced was written from memory and sent /look to the wrong
    page for most of the siddur — the regressions are named individually
    because each one was a real wrong answer.
    """

    @pytest.mark.parametrize("query,page", [
        ("shema", 42),                 # was 79 — Kaddish D'Rabbanan
        ("the shema", 42),
        ("amidah", 45),                # was 257 — Minchah for Shabbat
        ("shemoneh esrei", 45),
        ("birkat hamazon", 88),        # was 355 — the prayer for rain
        ("bentching", 88),
        ("sheva berachot", 98),        # was 173
        ("bedtime shema", 141),        # was 277
        ("pirkei avot", 271),          # was 533
        ("kiddush levanah", 301),      # was 597 — past the end of the book's scans
        ("hallel", 307),               # was 609
        ("chanukah", 389),             # was 773
        ("ein kelokeinu", 78),         # was 277
        ("six remembrances", 84),      # was 278
        ("ana bekoach", 22),           # verified against the page itself
        ("ketoret", 19),               # the printed "KETORET — INCENSE" heading
        ("tzitzit", 9), ("tallit", 10), ("tefillin", 11),
    ])
    def test_pages(self, query, page):
        assert siddur_lookup(query) == page

    def test_the_longest_match_wins(self):
        """'the amidah for shabbat' is one prayer, not two overlapping names."""
        assert siddur_lookup("the amidah for shabbat please") == 211
        assert siddur_lookup("what page is the amidah on") == 45

    def test_a_short_name_does_not_match_inside_a_word(self):
        """'tal' (the prayer for dew) must not answer a question about a tallit."""
        assert siddur_lookup("tallit") == 10
        assert siddur_lookup("tal") == 353

    def test_case_and_spacing_do_not_matter(self):
        assert siddur_lookup("  Birkat   Hamazon ") == 88

    def test_an_unknown_prayer_is_none(self):
        assert siddur_lookup("the prayer for finding a parking space") is None
        assert siddur_lookup("") is None

    def test_the_contents_run_in_page_order(self):
        """A transcription slip in the table shows up here first."""
        pages = [page for page, _, _ in SIDDUR_CONTENTS]
        assert pages == sorted(pages)

    def test_every_name_resolves_to_its_own_page(self):
        for page, title, aliases in SIDDUR_CONTENTS:
            for name in (title.lower(), *aliases):
                # A later section may share a name; the first one wins, and
                # what matters is that every name resolves to a real page.
                assert SIDDUR_INDEX[name] <= page

    def test_pages_beyond_the_scans_are_still_listed(self):
        """The book runs to 645; the scans stop at 587. /look should still
        be able to say where to turn in the physical siddur."""
        assert siddur_lookup("transliterations") == 622
        with pytest.raises(ValueError, match="scan set"):
            siddur_page_images(622)


class TestRateLimit:
    """Preview models cap concurrent requests; a 429 is a wait, not a failure."""

    class Sequence:
        """A session that hands back a scripted list of responses."""

        def __init__(self, responses):
            self.responses = list(responses)
            self.posts = 0

        def post(self, url, **kwargs):
            self.posts += 1
            return self.responses.pop(0)

    def limited(self, retry_after=0.0):
        payload = {"error": {"type": "rate_limit_error", "retry_after": retry_after}}
        resp = FakeResponse(payload, status=429)
        resp.headers = {}
        return resp

    def ok(self):
        resp = FakeResponse({
            "choices": [{"message": {"content": "shalom"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })
        resp.headers = {}
        return resp

    def test_it_waits_and_retries(self, monkeypatch):
        monkeypatch.setattr("rabbai.llm.time.sleep", lambda s: None)
        session = self.Sequence([self.limited(), self.limited(), self.ok()])
        client = NeuralWattClient(Config(api_key="k"), session)
        assert client.complete([{"role": "user", "content": "hi"}]).content == "shalom"
        assert session.posts == 3

    def test_it_gives_up_eventually(self, monkeypatch):
        monkeypatch.setattr("rabbai.llm.time.sleep", lambda s: None)
        session = self.Sequence([self.limited() for _ in range(9)])
        client = NeuralWattClient(Config(api_key="k"), session)
        with pytest.raises(LLMError, match="429"):
            client.complete([{"role": "user", "content": "hi"}])

    def test_the_provider_sets_the_delay(self):
        from rabbai.llm import _retry_after

        resp = self.limited(retry_after=2.0)
        assert _retry_after(resp, 0) == 2.0
        assert _retry_after(resp, 2) == 8.0  # doubling, as the API asks

    def test_a_missing_hint_still_backs_off(self):
        from rabbai.llm import _retry_after

        resp = FakeResponse({}, status=429)
        resp.headers = {}
        assert _retry_after(resp, 0) == 1.0

    def test_other_errors_are_not_retried(self):
        resp = FakeResponse({"error": "nope"}, status=500)
        resp.headers = {}
        session = self.Sequence([resp])
        client = NeuralWattClient(Config(api_key="k"), session)
        with pytest.raises(LLMError, match="500"):
            client.complete([{"role": "user", "content": "hi"}])
        assert session.posts == 1
