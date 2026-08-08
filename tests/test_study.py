"""Orchestration tests — the study layer with every collaborator faked."""

import pytest

from rabbai.config import Config
from rabbai.db import Database
from rabbai.llm import Completion, Energy
from rabbai.prompts import build_system_prompt
from rabbai.sefaria import Passage
from rabbai.study import StudySession


class FakeLLM:
    def __init__(self, completions=None, stream_events=None):
        self.completions = list(completions or [])
        self.stream_events = stream_events or []
        self.calls = []

    def complete(self, messages, *, system="", tier="ops", **kwargs):
        self.calls.append({"messages": messages, "system": system, "tier": tier})
        if self.completions:
            return self.completions.pop(0)
        return Completion(content="answer", tier=tier, model="fake", finish_reason="stop")

    def stream(self, messages, *, system="", tier="deep", **kwargs):
        self.calls.append({"messages": messages, "system": system, "tier": tier})
        yield from self.stream_events


class FakeSefaria:
    def __init__(self, passage=None, rashi=None):
        self.passage = passage or Passage(ref="X 1:1", hebrew=["עברית"], english=["English"])
        self.rashi = rashi or Passage(ref="Rashi on X 1:1")

    def text(self, ref, **kwargs):
        return self.passage

    def rashi_on(self, ref):
        return self.rashi


class FakeVault:
    def __init__(self):
        self.notes = []

    def write_study_note(self, **kwargs):
        self.notes.append(kwargs)
        return None

    def write_profile(self, content, filename="student-profile.md"):
        return None


class FakeTrainlog:
    def __init__(self):
        self.records = []

    def log(self, **kwargs):
        self.records.append(kwargs)


@pytest.fixture
def parts():
    return {
        "cfg": Config(api_key="k"),
        "store": Database(path=":memory:"),
        "texts": FakeSefaria(),
        "vault": FakeVault(),
        "trainlog": FakeTrainlog(),
    }


def make_session(parts, llm):
    return StudySession(
        cfg=parts["cfg"],
        llm=llm,
        store=parts["store"],
        texts=parts["texts"],
        vault=parts["vault"],
        trainlog=parts["trainlog"],
    )


class TestPrepare:
    def test_creates_a_conversation(self, parts):
        s = make_session(parts, FakeLLM())
        prep = s.prepare("hello", mode="chat")
        assert prep["conversation_id"]
        assert parts["store"].get_conversation(prep["conversation_id"])

    def test_learning_mode_routes_deep(self, parts):
        s = make_session(parts, FakeLLM())
        assert s.prepare("anything", mode="learning")["tier"] == "deep"

    def test_unknown_mode_falls_back_to_chat(self, parts):
        s = make_session(parts, FakeLLM())
        assert s.prepare("hi", mode="nonsense")["mode"] == "chat"

    def test_ref_pulls_text_into_context(self, parts):
        s = make_session(parts, FakeLLM())
        prep = s.prepare("explain", mode="learning", ref="X 1:1")
        assert "The text under study" in prep["system"]
        assert "עברית" in prep["system"]


class TestVisionTier:
    """A page scan has to reach a model with eyes, whatever the router thinks."""

    def images(self, tmp_path):
        page = tmp_path / "he.png"
        page.write_bytes(b"\x89PNG")
        return [page]

    def test_images_override_the_routed_tier(self, parts, tmp_path):
        parts["cfg"].vision_model = "kimi-k3-fast"
        s = make_session(parts, FakeLLM())
        # "did I daven today?" is a textbook ops question — with a page
        # attached it still has to go to the model that can see the page.
        prep = s.prepare("what is this?", mode="chat", images=self.images(tmp_path))
        assert prep["tier"] == "vision"
        assert parts["cfg"].model_for(prep["tier"]) == "kimi-k3-fast"

    def test_no_vision_model_leaves_the_tier_alone(self, parts, tmp_path):
        parts["cfg"].vision_model = ""
        s = make_session(parts, FakeLLM())
        prep = s.prepare("anything", mode="learning", images=self.images(tmp_path))
        assert prep["tier"] == "deep"

    def test_a_turn_without_images_is_never_vision(self, parts):
        parts["cfg"].vision_model = "kimi-k3-fast"
        s = make_session(parts, FakeLLM())
        assert s.prepare("anything", mode="learning")["tier"] == "deep"

    def test_the_prompt_stops_denying_it_can_see(self, parts, tmp_path):
        parts["cfg"].vision_model = "kimi-k3-fast"
        s = make_session(parts, FakeLLM())
        with_page = s.prepare("what is here?", images=self.images(tmp_path))["system"]
        without = s.prepare("what is here?")["system"]
        assert "cannot see the siddur's pages" in without
        assert "cannot see the siddur's pages" not in with_page
        assert "The page in front of you" in with_page

    def test_the_call_carries_the_images(self, parts, tmp_path):
        parts["cfg"].vision_model = "kimi-k3-fast"
        pages = self.images(tmp_path)

        class Recording(FakeLLM):
            seen = None

            def complete(self, messages, *, system="", tier="ops", images=None, **kw):
                Recording.seen = images
                return super().complete(messages, system=system, tier=tier)

        s = make_session(parts, Recording())
        s.ask("read this", images=pages)
        assert Recording.seen == pages


class TestAsk:
    def test_persists_both_turns(self, parts):
        s = make_session(parts, FakeLLM())
        result = s.ask("What is chesed?", mode="chat")
        messages = parts["store"].messages(result.conversation_id)
        assert [m["role"] for m in messages] == ["user", "assistant"]

    def test_records_energy(self, parts):
        completion = Completion(
            content="a", tier="ops", model="fake", finish_reason="stop",
            energy=Energy(joules=1.25, carbon_g=0.0004),
        )
        s = make_session(parts, FakeLLM([completion]))
        s.ask("hi")
        assert parts["store"].energy_totals()["joules"] == 1.25

    def test_retries_on_ops_when_reasoning_ate_the_budget(self, parts):
        truncated = Completion(content="", reasoning="thinking...", tier="deep",
                               finish_reason="length")
        rescued = Completion(content="the answer", tier="ops", finish_reason="stop")
        llm = FakeLLM([truncated, rescued])
        s = make_session(parts, llm)

        result = s.ask("Explain the Rambam's view of the soul", mode="learning")

        assert result.content == "the answer"
        assert [c["tier"] for c in llm.calls] == ["deep", "ops"]

    def test_learning_writes_a_vault_note(self, parts):
        s = make_session(parts, FakeLLM())
        s.ask("walk me through", mode="learning", ref="X 1:1")
        assert len(parts["vault"].notes) == 1
        assert parts["vault"].notes[0]["ref"] == "X 1:1"

    def test_chat_does_not_write_a_vault_note(self, parts):
        s = make_session(parts, FakeLLM())
        s.ask("quick question", mode="chat")
        assert parts["vault"].notes == []

    def test_every_turn_is_logged_for_training(self, parts):
        s = make_session(parts, FakeLLM())
        s.ask("hi")
        assert len(parts["trainlog"].records) == 1
        assert parts["trainlog"].records[0]["assistant"] == "answer"

    def test_conversation_continues_with_history(self, parts):
        llm = FakeLLM()
        s = make_session(parts, llm)
        first = s.ask("first question")
        s.ask("second question", conversation_id=first.conversation_id)

        # The second call must carry the first exchange.
        sent = llm.calls[-1]["messages"]
        assert any(m["content"] == "first question" for m in sent)


class TestStream:
    def test_yields_start_content_and_saved(self, parts):
        events = [
            {"type": "reasoning", "text": "hmm"},
            {"type": "content", "text": "Loving-"},
            {"type": "content", "text": "kindness."},
            {"type": "done", "usage": {"prompt_tokens": 5, "completion_tokens": 4},
             "model": "glm-5.2", "tier": "deep"},
        ]
        s = make_session(parts, FakeLLM(stream_events=events))
        out = list(s.stream("What is chesed?", mode="learning"))

        kinds = [e["type"] for e in out]
        assert kinds[0] == "start"
        assert "saved" in kinds

        conversation_id = out[0]["conversation_id"]
        messages = parts["store"].messages(conversation_id)
        assert messages[-1]["content"] == "Loving-kindness."
        assert messages[-1]["reasoning"] == "hmm"

    def test_empty_content_reports_an_error_and_saves_nothing(self, parts):
        events = [
            {"type": "reasoning", "text": "thinking forever"},
            {"type": "done", "usage": {}, "finish_reason": "length"},
        ]
        s = make_session(parts, FakeLLM(stream_events=events))
        out = list(s.stream("hard question"))

        errors = [e for e in out if e["type"] == "error"]
        assert errors and "budget" in errors[0]["message"]

        conversation_id = out[0]["conversation_id"]
        assert parts["store"].messages(conversation_id) == []


class TestPrompt:
    """The assembled system prompt.

    Every test here uses a profile written into tmp_path. The suite used to
    read whatever profile happened to be on the machine, which passed on the
    author's laptop and nowhere else — and quietly asserted the contents of
    somebody's private file.
    """

    @pytest.fixture
    def cfg(self, tmp_path):
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / "student.md").write_text(
            "# Who you are teaching\n\nDvora. Pronouns: she/her.\n\n"
            "- **Hebrew:** I read slowly, and only with nikkud.\n",
            encoding="utf-8",
        )
        (profile / "questions.md").write_text(
            "# My anchor questions\n\n1. What is God?\n", encoding="utf-8"
        )
        return Config(api_key="k", profile_dir=profile)

    def test_holds_more_than_one_tradition(self):
        prompt = build_system_prompt("learning")
        assert "Sephardic" in prompt and "Chassidic" in prompt
        assert "l'chshov" in prompt or "לחשוב" in prompt

    def test_each_mode_has_its_own_rules(self):
        assert "QUIZ" in build_system_prompt("quiz")
        assert "REMINDER" in build_system_prompt("reminder")

    def test_context_is_appended(self):
        prompt = build_system_prompt("chat", context="SOME TEXT HERE")
        assert "SOME TEXT HERE" in prompt

    def test_the_profile_is_loaded(self, cfg):
        prompt = build_system_prompt("chat", cfg=cfg)
        assert "Dvora" in prompt
        assert "she/her" in prompt
        assert "only with nikkud" in prompt

    def test_the_observed_file_is_folded_in_when_it_exists(self, cfg):
        (cfg.profile_dir / "observed.md").write_text(
            "## Where she is\n- Halfway through Devarim.\n", encoding="utf-8"
        )
        prompt = build_system_prompt("chat", cfg=cfg)
        assert "Observed over time" in prompt
        assert "Halfway through Devarim" in prompt

    def test_no_profile_says_so_rather_than_inventing_a_student(self, tmp_path):
        """A model given no student will make one up, in detail, and teach it."""
        prompt = build_system_prompt("chat", cfg=Config(profile_dir=tmp_path / "none"))
        assert "No profile has been written yet" in prompt
        assert "run `rabbi setup`" in prompt
        assert "they/them" in prompt

    def test_it_never_assumes_a_gender(self, tmp_path):
        """The prompt used to say he/his/him about a hundred times."""
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / "student.md").write_text("Alex.", encoding="utf-8")
        prompt = build_system_prompt("learning", cfg=Config(profile_dir=profile))
        for pronoun in (" he ", " his ", " him ", " She ", " her "):
            assert pronoun not in prompt, f"{pronoun!r} is still in the prompt"
