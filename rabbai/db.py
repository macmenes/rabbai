"""SQLite storage: conversations, messages, prayer log, reminders.

Deliberately plain SQL — this runs on one machine for one user, and a schema
you can read in a terminal is worth more here than an ORM.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterator

from .config import Config, config as default_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL DEFAULT '',
    mode        TEXT    NOT NULL DEFAULT 'chat',
    ref         TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role             TEXT    NOT NULL,
    content          TEXT    NOT NULL,
    reasoning        TEXT    NOT NULL DEFAULT '',
    mode             TEXT    NOT NULL DEFAULT 'chat',
    tier             TEXT    NOT NULL DEFAULT '',
    model            TEXT    NOT NULL DEFAULT '',
    prompt_tokens    INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    energy_joules    REAL    NOT NULL DEFAULT 0,
    carbon_g         REAL    NOT NULL DEFAULT 0,
    created_at       TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);

CREATE TABLE IF NOT EXISTS prayer_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    day         TEXT    NOT NULL UNIQUE,
    modeh_ani   INTEGER NOT NULL DEFAULT 0,
    shema       INTEGER NOT NULL DEFAULT 0,
    avot        INTEGER NOT NULL DEFAULT 0,
    amida_blessing INTEGER NOT NULL DEFAULT 0,
    note        TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS study_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    day         TEXT    NOT NULL,
    ref         TEXT    NOT NULL DEFAULT '',
    parsha      TEXT    NOT NULL DEFAULT '',
    summary     TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS kv (
    key         TEXT PRIMARY KEY,
    value       TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | None = None, cfg: Config | None = None):
        cfg = cfg or default_config
        self.path = Path(path) if path else cfg.db_path
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn: sqlite3.Connection | None = None
        self.init()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        # An in-memory DB dies with its connection, so hold one open.
        if str(self.path) == ":memory:":
            if self._memory_conn is None:
                self._memory_conn = sqlite3.connect(":memory:")
                self._memory_conn.row_factory = sqlite3.Row
                self._memory_conn.execute("PRAGMA foreign_keys = ON")
            yield self._memory_conn
            self._memory_conn.commit()
            return

        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    # -- conversations -----------------------------------------------------

    def create_conversation(self, title: str = "", mode: str = "chat", ref: str = "") -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, mode, ref, created_at, updated_at)"
                " VALUES (?,?,?,?,?)",
                (title, mode, ref, _now(), _now()),
            )
            return int(cur.lastrowid)

    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m"
                "  WHERE m.conversation_id = c.id) AS message_count"
                " FROM conversations c ORDER BY c.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
        return dict(row) if row else None

    def rename_conversation(self, conversation_id: int, title: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, _now(), conversation_id),
            )

    def prune_empty_conversations(self) -> int:
        """Drop conversations that never got a message.

        A turn interrupted before it persisted (Ctrl-C, a closed pipe) leaves
        the conversation row behind. Cheap to sweep on startup.
        """
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE id NOT IN"
                " (SELECT DISTINCT conversation_id FROM messages)"
            )
            return cur.rowcount or 0

    def delete_conversation(self, conversation_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))

    # -- messages ----------------------------------------------------------

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        *,
        reasoning: str = "",
        mode: str = "chat",
        tier: str = "",
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        energy_joules: float = 0.0,
        carbon_g: float = 0.0,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, reasoning, mode,"
                " tier, model, prompt_tokens, completion_tokens, energy_joules, carbon_g,"
                " created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    conversation_id, role, content, reasoning, mode, tier, model,
                    prompt_tokens, completion_tokens, energy_joules, carbon_g, _now(),
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (_now(), conversation_id),
            )
            return int(cur.lastrowid)

    def messages(self, conversation_id: int, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def recent_conversations(self, limit: int = 5) -> list[dict[str, Any]]:
        """Recent conversations with their last user + assistant messages."""
        with self.connect() as conn:
            convs = conn.execute(
                "SELECT c.id, c.title, c.mode, c.ref, c.created_at, c.updated_at,"
                " (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id) AS msg_count"
                " FROM conversations c"
                " WHERE EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id)"
                " ORDER BY c.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            result = []
            for c in convs:
                msgs = conn.execute(
                    "SELECT role, content FROM messages"
                    " WHERE conversation_id = ? AND content != ''"
                    " ORDER BY id DESC LIMIT 2",
                    (c["id"],),
                ).fetchall()
                msgs = list(reversed(msgs))
                last_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
                last_assistant = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
                result.append({
                    "id": c["id"],
                    "title": c["title"],
                    "mode": c["mode"],
                    "ref": c["ref"],
                    "updated_at": c["updated_at"],
                    "msg_count": c["msg_count"],
                    "last_user": last_user[:300],
                    "last_assistant": last_assistant[:500],
                })
            return result

    def history_for_model(self, conversation_id: int, turns: int = 20) -> list[dict[str, str]]:
        """Recent turns as role/content pairs. Reasoning is never replayed."""
        rows = self.messages(conversation_id)
        trimmed = rows[-turns:] if turns else rows
        return [
            {"role": r["role"], "content": r["content"]}
            for r in trimmed
            if r["content"].strip()
        ]

    # -- prayer log --------------------------------------------------------

    def log_prayer(
        self,
        *,
        day: str | None = None,
        modeh_ani: bool = False,
        shema: bool = False,
        avot: bool = False,
        amida_blessing: int = 0,
        note: str = "",
    ) -> None:
        day = day or date.today().isoformat()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO prayer_log (day, modeh_ani, shema, avot, amida_blessing,"
                " note, created_at) VALUES (?,?,?,?,?,?,?)"
                " ON CONFLICT(day) DO UPDATE SET"
                "  modeh_ani=excluded.modeh_ani, shema=excluded.shema,"
                "  avot=excluded.avot, amida_blessing=excluded.amida_blessing,"
                "  note=excluded.note",
                (day, int(modeh_ani), int(shema), int(avot), amida_blessing, note, _now()),
            )

    def prayer_history(self, days: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM prayer_log ORDER BY day DESC LIMIT ?", (days,)
            ).fetchall()
        return [dict(r) for r in rows]

    def streak(self) -> int:
        """Consecutive days ending today (or yesterday) meeting the daily floor."""
        rows = self.prayer_history(days=400)
        hit = {
            r["day"]
            for r in rows
            if r["modeh_ani"] and r["shema"] and r["avot"]
        }
        if not hit:
            return 0
        today = date.today()
        start = today if today.isoformat() in hit else today.fromordinal(today.toordinal() - 1)
        if start.isoformat() not in hit:
            return 0
        count = 0
        cursor = start
        while cursor.isoformat() in hit:
            count += 1
            cursor = date.fromordinal(cursor.toordinal() - 1)
        return count

    # -- study log ---------------------------------------------------------

    def log_study(self, ref: str, parsha: str = "", summary: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO study_log (day, ref, parsha, summary, created_at)"
                " VALUES (?,?,?,?,?)",
                (date.today().isoformat(), ref, parsha, summary, _now()),
            )

    def study_history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM study_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # -- key/value ---------------------------------------------------------

    def set_kv(self, key: str, value: Any) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO kv (key, value, updated_at) VALUES (?,?,?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value,"
                " updated_at=excluded.updated_at",
                (key, json.dumps(value), _now()),
            )

    def get_kv(self, key: str, default: Any = None) -> Any:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value"])
        except (ValueError, TypeError):
            return default

    # -- stats -------------------------------------------------------------

    def energy_totals(self) -> dict[str, float]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(energy_joules),0) AS joules,"
                " COALESCE(SUM(carbon_g),0) AS carbon,"
                " COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
                " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
                " COUNT(*) AS messages FROM messages WHERE role = 'assistant'"
            ).fetchone()
        return {
            "joules": float(row["joules"]),
            "carbon_g": float(row["carbon"]),
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
            "messages": int(row["messages"]),
        }


db = Database()
