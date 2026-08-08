"""HTTP API — JSON endpoints plus an SSE stream for chat."""

from __future__ import annotations

import json
from typing import Any, Iterator

from flask import Blueprint, Response, jsonify, request

from .config import config
from .db import db
from .llm import LLMError, client
from .sefaria import SefariaError, sefaria
from .study import MODES, session
from .trainlog import trainlog

api = Blueprint("api", __name__, url_prefix="/api")


def _sse(events: Iterator[dict[str, Any]]) -> Iterator[str]:
    for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def _body() -> dict[str, Any]:
    return request.get_json(silent=True) or {}


# -- chat ------------------------------------------------------------------


@api.post("/chat")
def chat_stream() -> Response:
    """Streaming turn. Emits reasoning and content as separate event types."""
    data = _body()
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    mode = data.get("mode") or "chat"
    ref = (data.get("ref") or "").strip()
    conversation_id = data.get("conversation_id")

    events = session.stream(
        message,
        mode=mode,
        ref=ref,
        conversation_id=int(conversation_id) if conversation_id else None,
    )
    return Response(
        _sse(events),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@api.post("/ask")
def ask() -> Response:
    """Blocking turn — for scripts and the Telegram bot."""
    data = _body()
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400
    try:
        result = session.ask(
            message,
            mode=data.get("mode") or "chat",
            ref=(data.get("ref") or "").strip(),
            conversation_id=(
                int(data["conversation_id"]) if data.get("conversation_id") else None
            ),
        )
    except LLMError as exc:
        return jsonify({"error": str(exc)}), 502
    return jsonify(
        {
            "content": result.content,
            "reasoning": result.reasoning,
            "tier": result.tier,
            "model": result.model,
            "mode": result.mode,
            "conversation_id": result.conversation_id,
            "energy_joules": result.energy_joules,
            "truncated": result.truncated,
        }
    )


# -- conversations ---------------------------------------------------------


@api.get("/conversations")
def list_conversations() -> Response:
    return jsonify({"conversations": db.list_conversations()})


@api.get("/conversations/<int:conversation_id>")
def get_conversation(conversation_id: int) -> Response:
    conversation = db.get_conversation(conversation_id)
    if not conversation:
        return jsonify({"error": "not found"}), 404
    return jsonify({"conversation": conversation, "messages": db.messages(conversation_id)})


@api.delete("/conversations/<int:conversation_id>")
def delete_conversation(conversation_id: int) -> Response:
    db.delete_conversation(conversation_id)
    return jsonify({"ok": True})


# -- texts -----------------------------------------------------------------


@api.get("/parsha")
def parsha() -> Response:
    try:
        p = sefaria.parsha()
    except SefariaError as exc:
        return jsonify({"error": str(exc)}), 502
    return jsonify(
        {
            "name": p.name,
            "he_name": p.he_name,
            "ref": p.ref,
            "aliyot": p.aliyot,
            "haftarah": p.haftarah,
        }
    )


@api.get("/calendar")
def calendar() -> Response:
    try:
        return jsonify({"items": sefaria.calendar()})
    except SefariaError as exc:
        return jsonify({"error": str(exc)}), 502


@api.get("/text")
def text() -> Response:
    ref = (request.args.get("ref") or "").strip()
    if not ref:
        return jsonify({"error": "ref is required"}), 400
    try:
        passage = sefaria.text(ref)
        include_rashi = request.args.get("rashi", "1") not in {"0", "false", "no"}
        rashi = sefaria.rashi_on(ref) if include_rashi else None
    except SefariaError as exc:
        return jsonify({"error": str(exc)}), 502
    return jsonify(
        {
            "ref": passage.ref,
            "he_ref": passage.he_ref,
            "hebrew": passage.hebrew,
            "english": passage.english,
            "rashi": (rashi.english if rashi and not rashi.is_empty else []),
        }
    )


# -- prayer log ------------------------------------------------------------


@api.get("/prayer")
def prayer() -> Response:
    return jsonify({"history": db.prayer_history(), "streak": db.streak()})


@api.post("/prayer")
def log_prayer() -> Response:
    data = _body()
    db.log_prayer(
        day=data.get("day"),
        modeh_ani=bool(data.get("modeh_ani")),
        shema=bool(data.get("shema")),
        avot=bool(data.get("avot")),
        amida_blessing=int(data.get("amida_blessing") or 0),
        note=(data.get("note") or "").strip(),
    )
    return jsonify({"ok": True, "streak": db.streak()})


# -- status ----------------------------------------------------------------


@api.get("/health")
def health() -> Response:
    """Config + connectivity check. Safe to hit from a browser."""
    problems = config.validate()
    models: list[str] = []
    reachable = False
    try:
        models = client.list_models()
        reachable = True
    except LLMError as exc:
        problems.append(str(exc))

    configured = {config.model_deep, config.model_ops}
    if reachable:
        missing = sorted(configured - set(models))
        if missing:
            problems.append(
                f"Configured model(s) not in the live catalog: {', '.join(missing)}"
            )

    return jsonify(
        {
            "ok": not problems,
            "problems": problems,
            "provider": config.base_url,
            "models": {"deep": config.model_deep, "ops": config.model_ops},
            "provider_reachable": reachable,
            "available_models": models,
            "vault": str(config.vault_path) if config.vault_path else None,
            "telegram": bool(config.telegram_token),
            "energy": db.energy_totals(),
            "training_examples": trainlog.count(),
        }
    )


@api.get("/stats")
def stats() -> Response:
    return jsonify(
        {
            "energy": db.energy_totals(),
            "streak": db.streak(),
            "conversations": len(db.list_conversations(limit=1000)),
            "training_examples": trainlog.count(),
            "modes": list(MODES),
        }
    )
