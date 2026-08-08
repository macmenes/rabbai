from datetime import date, timedelta

import pytest

from rabbai.db import Database


@pytest.fixture
def store():
    return Database(path=":memory:")


class TestConversations:
    def test_create_and_fetch(self, store):
        cid = store.create_conversation(title="Re'eh", mode="learning", ref="Deut 11:26")
        conversation = store.get_conversation(cid)
        assert conversation["title"] == "Re'eh"
        assert conversation["mode"] == "learning"

    def test_messages_round_trip(self, store):
        cid = store.create_conversation()
        store.add_message(cid, "user", "What is chesed?")
        store.add_message(cid, "assistant", "Loving-kindness.", reasoning="hmm", tier="deep")

        messages = store.messages(cid)
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert messages[1]["reasoning"] == "hmm"
        assert messages[1]["tier"] == "deep"

    def test_history_for_model_drops_reasoning(self, store):
        cid = store.create_conversation()
        store.add_message(cid, "assistant", "answer", reasoning="secret thoughts")
        history = store.history_for_model(cid)
        assert history == [{"role": "assistant", "content": "answer"}]

    def test_history_skips_empty_content(self, store):
        cid = store.create_conversation()
        store.add_message(cid, "user", "real")
        store.add_message(cid, "assistant", "   ")
        assert len(store.history_for_model(cid)) == 1

    def test_delete_removes_messages(self, store):
        cid = store.create_conversation()
        store.add_message(cid, "user", "hi")
        store.delete_conversation(cid)
        assert store.get_conversation(cid) is None
        assert store.messages(cid) == []

    def test_list_includes_message_count(self, store):
        cid = store.create_conversation(title="x")
        store.add_message(cid, "user", "a")
        store.add_message(cid, "assistant", "b")
        assert store.list_conversations()[0]["message_count"] == 2


class TestPrayerLog:
    def test_upsert_on_same_day(self, store):
        store.log_prayer(day="2026-08-01", modeh_ani=True)
        store.log_prayer(day="2026-08-01", modeh_ani=True, shema=True, avot=True)
        history = store.prayer_history()
        assert len(history) == 1
        assert history[0]["shema"] == 1

    def test_streak_counts_back_from_today(self, store):
        today = date.today()
        for offset in range(3):
            day = (today - timedelta(days=offset)).isoformat()
            store.log_prayer(day=day, modeh_ani=True, shema=True, avot=True)
        assert store.streak() == 3

    def test_streak_breaks_on_gap(self, store):
        today = date.today()
        store.log_prayer(day=today.isoformat(), modeh_ani=True, shema=True, avot=True)
        gap_day = (today - timedelta(days=2)).isoformat()
        store.log_prayer(day=gap_day, modeh_ani=True, shema=True, avot=True)
        assert store.streak() == 1

    def test_partial_day_does_not_count(self, store):
        store.log_prayer(day=date.today().isoformat(), modeh_ani=True)  # no shema/avot
        assert store.streak() == 0

    def test_streak_is_zero_with_no_log(self, store):
        assert store.streak() == 0


class TestStats:
    def test_energy_totals_sum_assistant_messages_only(self, store):
        cid = store.create_conversation()
        store.add_message(cid, "user", "q", energy_joules=99.0)  # must be ignored
        store.add_message(cid, "assistant", "a", energy_joules=2.5, carbon_g=0.001,
                          prompt_tokens=10, completion_tokens=20)
        store.add_message(cid, "assistant", "b", energy_joules=1.5)

        totals = store.energy_totals()
        assert totals["joules"] == 4.0
        assert totals["messages"] == 2
        assert totals["prompt_tokens"] == 10

    def test_kv_round_trip(self, store):
        store.set_kv("amida", {"blessing": 8})
        assert store.get_kv("amida")["blessing"] == 8
        assert store.get_kv("missing", "fallback") == "fallback"

    def test_study_log(self, store):
        store.log_study(ref="Deut 11:26", summary="blessing and curse")
        rows = store.study_history()
        assert rows[0]["ref"] == "Deut 11:26"
