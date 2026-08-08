"""The observer — builds a profile of the student from his own conversations.

Runs on the operational tier (no reasoning, cheap) over recent transcripts and
rewrites `profile/observed.md`, which `prompts.load_profile` folds back
into the system prompt. That is the feedback loop: what RabbAI notices this
week shapes how it teaches next week.

Run it by hand, or from cron:
    0 3 * * *  cd ~/rabbai && .venv/bin/python -m rabbai.observer
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime

from .config import config
from .db import db
from .llm import LLMError, client
from .obsidian import vault
from .prompts import OBSERVED_FILE, refresh

OBSERVER_SYSTEM = """\
You are the observer for RabbAI, a private Torah study tool. You read a
student's recent study transcripts and maintain a short profile of him that
will be fed back into the teacher's system prompt.

Write only what the transcripts actually support. This profile changes how he
is taught, so a wrong inference does real damage — if the evidence is thin, say
less. Do not speculate about his emotional state, his family, or his beliefs
beyond what he plainly said.

Produce Markdown with exactly these sections, each 2-5 short bullets:

## Where he is
What he is actually studying now, and how far in.

## What he has grasped
Concepts he has demonstrably understood — not topics that were merely covered.

## What keeps coming back
Questions or confusions he has raised more than once, still unresolved.

## How to teach him better
Concrete, specific adjustments. "He asks for the Hebrew root every time — give
it unprompted" is useful. "Be clear and helpful" is not.

No preamble, no closing summary. Start at the first heading.
"""


def gather(limit: int = 40) -> str:
    """Recent exchanges, oldest first, trimmed to something a model can read."""
    chunks: list[str] = []
    for conversation in reversed(db.list_conversations(limit=limit)):
        messages = db.messages(conversation["id"])
        if len(messages) < 2:
            continue
        header = (
            f"### {conversation['created_at'][:10]} · {conversation['mode']}"
            + (f" · {conversation['ref']}" if conversation["ref"] else "")
        )
        body = []
        for m in messages:
            who = "STUDENT" if m["role"] == "user" else "RABBAI"
            body.append(f"{who}: {m['content'][:1200]}")
        chunks.append(header + "\n" + "\n".join(body))
    return "\n\n".join(chunks)


def run(*, dry_run: bool = False, limit: int = 40) -> int:
    transcripts = gather(limit=limit)
    if not transcripts.strip():
        print("observer: no conversations yet — nothing to build a profile from")
        return 0

    # Keep the payload bounded; the ops tier has a modest budget.
    if len(transcripts) > 60_000:
        transcripts = transcripts[-60_000:]

    prayer = db.prayer_history(days=30)
    floor_note = ""
    if prayer:
        hits = sum(1 for r in prayer if r["modeh_ani"] and r["shema"] and r["avot"])
        floor_note = (
            f"\n\nPrayer log: {hits} of the last {len(prayer)} recorded days met the "
            f"daily floor. Current streak: {db.streak()} days."
        )

    try:
        completion = client.complete(
            [{"role": "user", "content": transcripts + floor_note}],
            system=OBSERVER_SYSTEM,
            tier="ops",
            max_tokens=1800,
        )
    except LLMError as exc:
        print(f"observer: {exc}", file=sys.stderr)
        return 1

    profile = completion.content.strip()
    if not profile:
        print("observer: model returned nothing", file=sys.stderr)
        return 1

    stamped = (
        f"<!-- generated {datetime.now().isoformat(timespec='seconds')} "
        f"from {len(transcripts)} chars of transcript -->\n\n{profile}\n"
    )

    if dry_run:
        print(stamped)
        return 0

    target = config.profile_dir / OBSERVED_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(stamped, encoding="utf-8")
    refresh()  # drop the prompt cache so the next turn picks it up

    written = vault.write_profile(profile)
    print(f"observer: wrote {target}")
    if written:
        print(f"observer: mirrored to {written}")
    if completion.energy.joules:
        print(f"observer: {completion.energy.joules:.1f} J")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rabbai.observer")
    parser.add_argument("--dry-run", action="store_true", help="print instead of writing")
    parser.add_argument("--limit", type=int, default=40, help="conversations to read")
    args = parser.parse_args(argv)
    return run(dry_run=args.dry_run, limit=args.limit)


if __name__ == "__main__":
    sys.exit(main())
