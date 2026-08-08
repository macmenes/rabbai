"""Study orchestration — the layer both the web API and the Telegram bot call.

Everything that decides *what RabbAI does* for a given turn lives here:
routing, context assembly from Sefaria, prompt building, calling the model,
persisting the exchange, and fanning out to the vault and the training log.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .config import Config, config as default_config
from .db import Database, db as default_db
from .llm import Completion, LLMError, NeuralWattClient, client as default_client
from .obsidian import VaultWriter, vault as default_vault
from .prompts import build_system_prompt
from .router import classify
from .sefaria import Passage, SefariaClient, SefariaError, sefaria as default_sefaria
from .siddur import corpus as siddur_corpus
from . import tools
from .tools import SCHEMAS as TOOL_SCHEMAS
from .trainlog import TrainingLogger, trainlog as default_trainlog

MODES = ("learning", "chat", "recap", "quiz", "reminder", "davening")

#: How many lines of a prayer to put in front of the model. The Shemoneh Esrei
#: runs to 500+ aligned lines — the whole thing would crowd out the profile and
#: the conversation, and a turn works one part of a prayer anyway.
SIDDUR_CONTEXT_LINES = 70

#: How many times the model may call tools before it must answer with what it
#: has. Two rounds covers "search, then read the ref you found"; beyond that a
#: model is usually looping rather than converging.
MAX_TOOL_ROUNDS = 3

#: Said to the model on the final round to make it stop searching and answer.
#:
#: Getting this to work took measuring. `tool_choice: "none"` is accepted and
#: then ignored by the provider — the model calls tools anyway and the turn
#: ends with nothing to show. Removing `tools` instead makes it write raw
#: `<tool_call>siddur_page(prayer="…")</tool_call>` into the prose. Only both
#: together — no schemas, plus this instruction — produce an actual answer.
FINAL_ROUND_NUDGE = (
    "You now have everything you need. Answer him directly in prose now. "
    "Do not call any tool, and do not write any tool-call markup."
)


def _merge_usage(final: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Add one round's `done` event into the running total for the turn.

    A turn that used tools is several completions, but it cost the user one
    question — so the tokens are summed and reported once rather than printed
    after every round.
    """
    if not final:
        return dict(event)
    merged = dict(event)
    old = final.get("usage") or {}
    new = event.get("usage") or {}
    merged["usage"] = {
        k: int(old.get(k) or 0) + int(new.get(k) or 0)
        for k in set(old) | set(new)
        if isinstance(old.get(k, 0), int) and isinstance(new.get(k, 0), int)
    }
    return merged


@dataclass
class TurnResult:
    content: str
    reasoning: str
    tier: str
    model: str
    mode: str
    ref: str
    conversation_id: int
    energy_joules: float = 0.0
    truncated: bool = False


class StudySession:
    def __init__(
        self,
        *,
        cfg: Config | None = None,
        llm: NeuralWattClient | None = None,
        store: Database | None = None,
        texts: SefariaClient | None = None,
        vault: VaultWriter | None = None,
        trainlog: TrainingLogger | None = None,
    ):
        self.cfg = cfg or default_config
        self.llm = llm or default_client
        self.db = store or default_db
        self.sefaria = texts or default_sefaria
        self.vault = vault or default_vault
        self.trainlog = trainlog or default_trainlog

    # -- context -----------------------------------------------------------

    def build_context(
        self, *, ref: str = "", mode: str = "chat", prayer: str = ""
    ) -> str:
        """Assemble per-turn context: recent memory, text under study, prayer state."""
        blocks: list[str] = []

        # Cross-conversation memory: always present so the rabbi remembers
        # what was discussed recently, even in a new conversation.
        memory = self._recent_memory(limit=5)
        if memory:
            blocks.append(memory)

        if prayer:
            block = self.siddur_context(prayer)
            if block:
                blocks.append(block)
            else:
                blocks.append(
                    f"(No prayer matching {prayer!r} was found in the siddur corpus.)"
                )

        if ref:
            try:
                passage = self.sefaria.text(ref)
                if not passage.is_empty:
                    blocks.append("The text under study:\n\n" + passage.as_context())
                rashi = self.sefaria.rashi_on(ref)
                if not rashi.is_empty:
                    blocks.append(
                        "Rashi on this passage:\n\n" + rashi.as_context(limit=12)
                    )
            except SefariaError as exc:
                blocks.append(f"(Sefaria lookup for {ref!r} failed: {exc})")

        if mode in {"reminder", "recap"}:
            blocks.append(self._prayer_context())

        if mode in {"recap", "quiz"}:
            recent = self.db.study_history(limit=10)
            if recent:
                lines = [
                    f"- {r['day']}: {r['ref'] or r['parsha']} — {r['summary'][:200]}"
                    for r in recent
                ]
                blocks.append("Recent study:\n" + "\n".join(lines))

        return "\n\n".join(b for b in blocks if b.strip())

    def siddur_context(self, query: str, *, limit: int | None = None) -> str:
        """The nusach text of a prayer, plus its translation, ready for a prompt.

        Returns "" when the corpus was never fetched or nothing matches, so the
        caller can decide what to say rather than getting a half-built block.
        """
        limit = SIDDUR_CONTEXT_LINES if limit is None else limit
        book = siddur_corpus(self.cfg)
        if book is None:
            return ""

        # Prefer his nusach; the translation comes in via `counterparts` below.
        section = book.find_nusach(query) or book.find(query)
        if section is None:
            return ""

        parts = [
            "The prayer under study, from the siddur he davens "
            f"({section.nusach}):\n\n{section.as_context(limit=limit)}"
        ]

        # The Chabad text carries the nusach but rarely the English; its pinned
        # Metsudah counterpart supplies the translation.
        for match in book.counterparts(section):
            parts.append(
                f"English translation of the same prayer, from {match.nusach} "
                f"({match.ref}):\n\n{match.as_context(limit=limit)}"
            )

        if not section.has_english and not book.counterparts(section):
            parts.append(
                "(No freely-licensed English translation exists for this "
                "section — translate the Hebrew yourself.)"
            )

        return "\n\n".join(parts)

    def _recent_memory(self, limit: int = 5) -> str:
        """Summaries of recent conversations, for cross-conversation continuity."""
        convs = self.db.recent_conversations(limit=limit)
        if not convs:
            return ""
        lines = ["## What we were recently discussing\n"]
        for c in convs:
            ts = c["updated_at"][:16]
            title = c["title"][:60] if c["title"] else "untitled"
            mode = c["mode"]
            ref = f" · {c['ref']}" if c["ref"] else ""
            last_q = c["last_user"][:150] if c["last_user"] else ""
            last_a = c["last_assistant"][:200] if c["last_assistant"] else ""
            lines.append(f"- [{ts}] {title} ({mode}{ref})")
            if last_q:
                lines.append(f"  He asked: {last_q}")
            if last_a:
                lines.append(f"  You said: {last_a}")
        lines.append(
            "\nUse this to pick up threads and connect ideas across sessions."
            " If he references something from before, this is where it lives."
        )
        return "\n".join(lines)

    def _prayer_context(self) -> str:
        history = self.db.prayer_history(days=7)
        streak = self.db.streak()
        if not history:
            return "Prayer log: no entries recorded yet."
        lines = [f"Prayer log (streak on the daily floor: {streak} days):"]
        for row in history:
            parts = [
                "Modeh Ani" if row["modeh_ani"] else "—",
                "Shema" if row["shema"] else "—",
                "Avot" if row["avot"] else "—",
            ]
            amida = (
                f", Amida blessing {row['amida_blessing']}/19"
                if row["amida_blessing"]
                else ""
            )
            lines.append(f"- {row['day']}: {'/'.join(parts)}{amida}")
        return "\n".join(lines)

    # -- turns -------------------------------------------------------------

    def prepare(
        self,
        message: str,
        *,
        mode: str = "chat",
        ref: str = "",
        prayer: str = "",
        conversation_id: int | None = None,
        images: list[Path] | None = None,
    ) -> dict[str, Any]:
        """Everything needed to run a turn, without running it."""
        if mode not in MODES:
            mode = "chat"

        if conversation_id is not None:
            existing = self.db.get_conversation(conversation_id)
            if existing is None:
                conversation_id = None

        if conversation_id is None:
            title = (ref or prayer or message[:60] or mode).strip()
            conversation_id = self.db.create_conversation(title=title, mode=mode, ref=ref)

        routing = classify(message, mode)
        # A page image outranks the router: the question may be a one-liner,
        # but only a model with eyes can answer it at all.
        tier = "vision" if images and self.cfg.vision_model else routing.tier
        context = self.build_context(ref=ref, mode=mode, prayer=prayer)
        system = build_system_prompt(
            mode, cfg=self.cfg, context=context, images=bool(images)
        )
        history = self.db.history_for_model(conversation_id)

        return {
            "conversation_id": conversation_id,
            "mode": mode,
            "ref": ref,
            "tier": tier,
            "routing_reason": (
                f"{routing.reason} · page image → {self.cfg.vision_model}"
                if tier == "vision" else routing.reason
            ),
            "system": system,
            "history": history,
            "messages": history + [{"role": "user", "content": message}],
            "images": images,
        }

    def ask(
        self,
        message: str,
        *,
        mode: str = "chat",
        ref: str = "",
        prayer: str = "",
        conversation_id: int | None = None,
        images: list[Path] | None = None,
    ) -> TurnResult:
        """Run a blocking turn. Used by the Telegram bot and the CLI."""
        prep = self.prepare(
            message, mode=mode, ref=ref, prayer=prayer,
            conversation_id=conversation_id, images=images,
        )

        completion: Completion = self.llm.complete(
            prep["messages"], system=prep["system"], tier=prep["tier"],
            images=prep.get("images"),
        )

        if completion.truncated and not completion.content:
            # The whole budget went to reasoning. Retry on the short variant,
            # which does not reason at all, rather than returning nothing.
            completion = self.llm.complete(
                prep["messages"], system=prep["system"], tier="ops"
            )

        self.persist(prep, message, completion.content, completion.reasoning, completion)
        return TurnResult(
            content=completion.content,
            reasoning=completion.reasoning,
            tier=completion.tier,
            model=completion.model,
            mode=prep["mode"],
            ref=prep["ref"],
            conversation_id=prep["conversation_id"],
            energy_joules=completion.energy.joules,
            truncated=completion.truncated,
        )

    def stream(
        self,
        message: str,
        *,
        mode: str = "chat",
        ref: str = "",
        prayer: str = "",
        conversation_id: int | None = None,
        images: list[Path] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run a streaming turn, yielding events and persisting at the end."""
        prep = self.prepare(
            message, mode=mode, ref=ref, prayer=prayer,
            conversation_id=conversation_id, images=images,
        )

        yield {
            "type": "start",
            "conversation_id": prep["conversation_id"],
            "tier": prep["tier"],
            "routing": prep["routing_reason"],
            "mode": prep["mode"],
            "ref": prep["ref"],
        }

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        final: dict[str, Any] = {}

        # The model may ask for a source before it can answer. Each round is a
        # fresh stream over a conversation that has grown by the request and
        # its result; `MAX_TOOL_ROUNDS` stops a model that keeps searching
        # instead of answering from spending the budget in a loop.
        convo: list[dict[str, Any]] = list(prep["messages"])
        images = prep.get("images")

        for round_no in range(MAX_TOOL_ROUNDS + 1):
            calls: list[dict[str, Any]] = []
            last_round = round_no >= MAX_TOOL_ROUNDS
            if last_round:
                convo = convo + [{"role": "user", "content": FINAL_ROUND_NUDGE}]
            try:
                for event in self.llm.stream(
                    convo, system=prep["system"], tier=prep["tier"],
                    images=images,
                    tools=None if last_round else TOOL_SCHEMAS,
                ):
                    if event["type"] == "content":
                        content_parts.append(event["text"])
                    elif event["type"] == "reasoning":
                        reasoning_parts.append(event["text"])
                    elif event["type"] == "tool_calls":
                        calls = event["calls"]
                        continue  # the CLI hears about these below, one by one
                    elif event["type"] == "done":
                        # One turn, one token count: the per-round totals are
                        # accumulated and reported once, at the end.
                        final = _merge_usage(final, event)
                        continue
                    yield event
            except LLMError as exc:
                yield {"type": "error", "message": str(exc)}
                return

            if not calls:
                yield final
                break

            # Images belong to the first request only; replaying them each
            # round would re-upload them and blow out the context.
            images = None

            convo.append({
                "role": "assistant",
                "content": "".join(content_parts),
                "tool_calls": calls,
            })
            content_parts.clear()

            for call in calls:
                fn = call.get("function") or {}
                result = tools.run(fn.get("name", ""), fn.get("arguments", ""))
                yield {"type": "tool", "name": fn.get("name", ""), "note": result.note}
                convo.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": result.text,
                })

        content = "".join(content_parts).strip()
        reasoning = "".join(reasoning_parts).strip()
        usage = final.get("usage") or {}

        # A long passage can outrun max_tokens mid-sentence. Say so rather than
        # letting a truncated answer look complete.
        if final.get("finish_reason") == "length" and content:
            yield {
                "type": "truncated",
                "message": (
                    "Answer cut off at the token limit. Ask for fewer verses, "
                    "or raise RABBAI_MAX_TOKENS_DEEP."
                ),
            }

        if not content:
            yield {
                "type": "error",
                "message": (
                    "The model spent its whole budget reasoning and produced no answer. "
                    "Raise RABBAI_MAX_TOKENS_DEEP or ask a narrower question."
                ),
            }
            return

        self.persist(
            prep,
            message,
            content,
            reasoning,
            usage={
                "model": final.get("model", ""),
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": int(usage.get("completion_tokens") or 0),
            },
        )
        yield {"type": "saved", "conversation_id": prep["conversation_id"]}

    # -- persistence -------------------------------------------------------

    def persist(
        self,
        prep: dict[str, Any],
        user_message: str,
        content: str,
        reasoning: str,
        completion: Completion | None = None,
        usage: dict[str, Any] | None = None,
    ) -> None:
        """Store the exchange and fan out to the vault + training log."""
        conversation_id = prep["conversation_id"]
        model = completion.model if completion else (usage or {}).get("model", "")
        prompt_tokens = (
            completion.prompt_tokens if completion else (usage or {}).get("prompt_tokens", 0)
        )
        completion_tokens = (
            completion.completion_tokens
            if completion
            else (usage or {}).get("completion_tokens", 0)
        )
        joules = completion.energy.joules if completion else 0.0
        carbon = completion.energy.carbon_g if completion else 0.0

        self.db.add_message(
            conversation_id, "user", user_message, mode=prep["mode"], tier=prep["tier"]
        )
        self.db.add_message(
            conversation_id,
            "assistant",
            content,
            reasoning=reasoning,
            mode=prep["mode"],
            tier=prep["tier"],
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            energy_joules=joules,
            carbon_g=carbon,
        )

        if prep["mode"] == "learning":
            self.db.log_study(
                ref=prep["ref"], summary=content[:500]
            )
            self.vault.write_study_note(
                content=content,
                ref=prep["ref"],
                mode=prep["mode"],
                question=user_message,
            )

        self.trainlog.log(
            system=prep["system"],
            history=prep["history"],
            user=user_message,
            assistant=content,
            mode=prep["mode"],
            tier=prep["tier"],
            model=model,
            ref=prep["ref"],
            energy_joules=joules,
        )

    # -- scheduled touchpoints --------------------------------------------

    def morning_parsha(self) -> str:
        """The 7am push: this week's parsha and what to look for today."""
        parsha = self.sefaria.parsha()
        aliyah = parsha.aliyot[0] if parsha.aliyot else parsha.ref
        prompt = (
            f"This week's parsha is {parsha.name} ({parsha.he_name}), {parsha.ref}. "
            f"Today's portion: {aliyah}. Give the morning reminder."
        )
        result = self.ask(prompt, mode="reminder", ref=aliyah)
        return result.content

    def evening_checkin(self) -> str:
        """The 9pm push: prayer check-in."""
        streak = self.db.streak()
        prompt = (
            f"Evening check-in. Current streak on the daily floor: {streak} days. "
            "Ask about today."
        )
        result = self.ask(prompt, mode="reminder")
        return result.content


session = StudySession()
