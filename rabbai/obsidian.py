"""Obsidian vault writer.

Writes study notes as plain Markdown with YAML frontmatter into
`<vault>/<subdir>/`. Notes are keyed by date + reference so a second session on
the same verse appends rather than clobbering.

If no vault is configured this degrades to a no-op — the app runs fine without
one, it just stops writing notes.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path

from .config import Config, config as default_config

_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")


def slugify(text: str, fallback: str = "note") -> str:
    slug = _SLUG_RE.sub("-", (text or "").strip()).strip("-").lower()
    return slug[:80] or fallback


class VaultWriter:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or default_config

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.vault_path and self.cfg.vault_path.exists())

    @property
    def target_dir(self) -> Path | None:
        if not self.enabled:
            return None
        return self.cfg.vault_path / self.cfg.vault_subdir  # type: ignore[operator]

    def write_study_note(
        self,
        *,
        content: str,
        ref: str = "",
        parsha: str = "",
        mode: str = "learning",
        question: str = "",
        tags: list[str] | None = None,
    ) -> Path | None:
        """Write (or append to) today's note for this reference."""
        if not self.enabled or not content.strip():
            return None

        target = self.target_dir
        assert target is not None
        target.mkdir(parents=True, exist_ok=True)

        today = date.today().isoformat()
        stem = f"{today}-{slugify(ref or parsha or mode)}"
        path = target / f"{stem}.md"

        stamp = datetime.now().strftime("%H:%M")
        body_parts = []

        if not path.exists():
            frontmatter = [
                "---",
                f"date: {today}",
                f"mode: {mode}",
            ]
            if ref:
                frontmatter.append(f'ref: "{ref}"')
            if parsha:
                frontmatter.append(f'parsha: "{parsha}"')
            all_tags = ["rabbai", mode] + (tags or [])
            frontmatter.append("tags: [" + ", ".join(sorted(set(all_tags))) + "]")
            frontmatter.append("---")
            frontmatter.append("")
            title = ref or parsha or f"{mode.title()} — {today}"
            frontmatter.append(f"# {title}")
            body_parts.append("\n".join(frontmatter))
        else:
            body_parts.append("\n---\n")

        body_parts.append(f"\n## {stamp}")
        if question:
            body_parts.append(f"\n> {question.strip()}\n")
        body_parts.append("\n" + content.strip() + "\n")

        with path.open("a", encoding="utf-8") as fh:
            fh.write("\n".join(body_parts))

        return path

    def write_profile(self, content: str, filename: str = "student-profile.md") -> Path | None:
        """Mirror the observer's profile into the vault for human reading."""
        if not self.enabled or not content.strip():
            return None
        target = self.target_dir
        assert target is not None
        target.mkdir(parents=True, exist_ok=True)
        path = target / filename
        header = (
            "---\n"
            f"updated: {datetime.now().isoformat(timespec='seconds')}\n"
            "tags: [rabbai, profile]\n"
            "---\n\n"
        )
        path.write_text(header + content.strip() + "\n", encoding="utf-8")
        return path


vault = VaultWriter()
