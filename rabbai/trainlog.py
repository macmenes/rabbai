"""Training logger — emits JSONL for a future fine-tune.

One line per completed exchange, in the shape most SFT pipelines expect:
{"messages": [{"role": ..., "content": ...}, ...], "metadata": {...}}

The system prompt is recorded by hash rather than in full: it is long, it is
identical across thousands of rows, and it changes when the profile changes —
so the hash is the useful signal (which prompt version produced this exchange)
without the bulk.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Config, config as default_config


class TrainingLogger:
    def __init__(self, path: Path | None = None, cfg: Config | None = None):
        cfg = cfg or default_config
        self.path = Path(path) if path else cfg.trainlog_path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        system: str,
        history: list[dict[str, str]],
        user: str,
        assistant: str,
        mode: str = "chat",
        tier: str = "",
        model: str = "",
        ref: str = "",
        energy_joules: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not assistant.strip():
            return  # nothing worth learning from an empty completion

        record = {
            "messages": [
                *[
                    {"role": m["role"], "content": m["content"]}
                    for m in history
                    if m.get("content", "").strip()
                ],
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "metadata": {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": mode,
                "tier": tier,
                "model": model,
                "ref": ref,
                "energy_joules": energy_joules,
                "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest()[:16],
                **(extra or {}),
            },
        }

        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())


trainlog = TrainingLogger()
