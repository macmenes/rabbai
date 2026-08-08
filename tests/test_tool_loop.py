"""The tool-calling loop: delta accumulation, rounds, and the final answer.

The provider's quirks are pinned here as tests, because each one cost a
measurement to find and would be silently re-broken otherwise.
"""

import pytest

from rabbai.llm import _merge_tool_call_deltas, _messages_payload
from rabbai.study import FINAL_ROUND_NUDGE, MAX_TOOL_ROUNDS, _merge_usage


class TestDeltaAccumulation:
    """Streaming sends the id and name once, then arguments in fragments."""

    def test_fragments_join_into_one_call(self):
        calls = {}
        _merge_tool_call_deltas(calls, [
            {"index": 0, "id": "c1", "type": "function",
             "function": {"name": "search_torah", "arguments": ""}}])
        _merge_tool_call_deltas(calls, [
            {"index": 0, "function": {"arguments": '{"query"'}}])
        _merge_tool_call_deltas(calls, [
            {"index": 0, "function": {"arguments": ': "Ana BeKoach"}'}}])
        assert calls[0]["id"] == "c1"
        assert calls[0]["function"]["name"] == "search_torah"
        assert calls[0]["function"]["arguments"] == '{"query": "Ana BeKoach"}'

    def test_parallel_calls_stay_separate(self):
        calls = {}
        _merge_tool_call_deltas(calls, [
            {"index": 0, "id": "a", "function": {"name": "search_torah"}},
            {"index": 1, "id": "b", "function": {"name": "siddur_page"}}])
        _merge_tool_call_deltas(calls, [
            {"index": 1, "function": {"arguments": "{}"}}])
        assert calls[0]["function"]["name"] == "search_torah"
        assert calls[1]["function"]["arguments"] == "{}"
        assert calls[0]["function"]["arguments"] == ""

    def test_a_missing_index_defaults_to_zero(self):
        calls = {}
        _merge_tool_call_deltas(calls, [{"id": "a", "function": {"name": "x"}}])
        assert 0 in calls


class TestMessagesPayload:
    def test_tool_role_is_allowed_through(self):
        out = _messages_payload("", [{"role": "tool", "content": "r", "tool_call_id": "c1"}])
        assert out[0]["role"] == "tool"
        assert out[0]["tool_call_id"] == "c1"

    def test_assistant_keeps_its_tool_calls(self):
        calls = [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
        out = _messages_payload("", [{"role": "assistant", "content": "", "tool_calls": calls}])
        assert out[0]["tool_calls"] == calls

    def test_an_assistant_without_tool_calls_has_no_key(self):
        out = _messages_payload("", [{"role": "assistant", "content": "hi"}])
        assert "tool_calls" not in out[0]

    def test_an_unknown_role_still_falls_back_to_user(self):
        out = _messages_payload("", [{"role": "wizard", "content": "hi"}])
        assert out[0]["role"] == "user"


class TestUsageMerge:
    """A turn that used tools is several completions but one question."""

    def test_token_counts_are_summed_across_rounds(self):
        a = {"usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        b = {"usage": {"prompt_tokens": 400, "completion_tokens": 60}}
        merged = _merge_usage(a, b)
        assert merged["usage"]["completion_tokens"] == 80
        assert merged["usage"]["prompt_tokens"] == 500

    def test_the_first_round_is_taken_as_is(self):
        first = {"usage": {"completion_tokens": 7}, "model": "glm-5.2"}
        assert _merge_usage({}, first) == first

    def test_non_numeric_usage_fields_do_not_crash_the_merge(self):
        a = {"usage": {"completion_tokens": 5, "details": {"cached": 1}}}
        b = {"usage": {"completion_tokens": 5, "details": {"cached": 2}}}
        assert _merge_usage(a, b)["usage"]["completion_tokens"] == 10


class TestFinalRound:
    def test_the_nudge_forbids_both_calling_and_writing_markup(self):
        """Measured: dropping tools alone makes GLM emit `<tool_call>` as prose,
        and the instruction alone leaves it still calling tools. Both are needed."""
        text = FINAL_ROUND_NUDGE.lower()
        assert "do not call any tool" in text
        assert "markup" in text

    def test_there_is_a_round_budget(self):
        assert 1 <= MAX_TOOL_ROUNDS <= 5
