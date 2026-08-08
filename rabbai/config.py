"""Configuration for RabbAI.

All settings come from the environment, optionally via a .env file. Nothing
here reaches out to the network.

## Where things live

Everything the program *writes* — your key, your profile, your conversations,
your siddur scans — lives under one directory, `~/.rabbai` by default and
`$RABBAI_HOME` if you move it. Nothing is written next to the code, so the
package can be installed read-only from a wheel, upgraded, or deleted without
taking your study with it.

A checkout keeps its own `.env` for development, and that one is read first,
so working on the code does not touch the installed copy's state.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

#: The checkout (or site-packages parent) the code was loaded from. Used only
#: to find a development .env and the profile templates that ship with it.
ROOT = Path(__file__).resolve().parent.parent
PACKAGE = Path(__file__).resolve().parent


def home() -> Path:
    """The directory this installation keeps its state in."""
    return Path(os.environ.get("RABBAI_HOME", "~/.rabbai")).expanduser()


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader — real env vars always win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


# A checkout's .env wins over the installed one: `setdefault` means the first
# file to define a key keeps it, and someone editing the code wants the
# settings sitting next to the code they are editing.
_load_dotenv(ROOT / ".env")
_load_dotenv(home() / ".env")


def _bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


#: How much of a reasoning model's thinking reaches the screen.
THINKING_MODES = ("line", "off", "full")


def _thinking(name: str = "RABBAI_THINKING", default: str = "line") -> str:
    """One of THINKING_MODES. Anything else falls back to the default rather
    than failing at launch — a typo in .env should not cost you the app."""
    raw = (os.environ.get(name) or default).strip().lower()
    if raw in {"0", "none", "no", "hide", "quiet"}:
        return "off"
    if raw in {"1", "all", "verbose", "yes"}:
        return "full"
    return raw if raw in THINKING_MODES else default


@dataclass
class Config:
    """Runtime configuration.

    The two-tier router is the heart of this: deep theology and learning go to
    the reasoning model, everything operational goes to the short (no-reasoning)
    variant, which is roughly a third of the energy per call.
    """

    # --- NeuralWatt (OpenAI-compatible, energy-priced) ---
    api_key: str = field(default_factory=lambda: os.environ.get("NEURALWATT_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: os.environ.get(
            "NEURALWATT_BASE_URL", "https://api.neuralwatt.com/v1"
        ).rstrip("/")
    )

    # --- Two-tier model router ---
    # Deep tier: the reasoning model, for theology and working through a text.
    model_deep: str = field(
        default_factory=lambda: os.environ.get("RABBAI_MODEL_DEEP", "kimi-k3")
    )
    # Operational tier: the same model with thinking off.
    model_ops: str = field(
        default_factory=lambda: os.environ.get("RABBAI_MODEL_OPS", "kimi-k3-fast")
    )

    # Reasoning models spend a large share of the budget before the first
    # content token, and a full aliyah worked verse-by-verse is a long answer.
    # Measured: ~30 verses of Chumash with Rashi overruns 6000. Leave headroom.
    max_tokens_deep: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_MAX_TOKENS_DEEP", "16000"))
    )
    max_tokens_ops: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_MAX_TOKENS_OPS", "1500"))
    )
    temperature: float = field(
        default_factory=lambda: float(os.environ.get("RABBAI_TEMPERATURE", "0.6"))
    )
    request_timeout: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_TIMEOUT", "180"))
    )

    #: Model that siddur page images are sent to. glm-5.2 is text-only, so a
    #: page has to be routed away from the conversational model to be seen at
    #: all. This stayed empty while the only model on NeuralWatt that could see
    #: images was gemma-4-31b, which transcribed page 22's Ana BeKoach as
    #: "אנא בבחנא מינך" — wrong in a way that reads as right.
    #:
    #: kimi-k3-fast can genuinely read vocalized Hebrew. Held against page 355
    #: it returned the printed page number, the running head תפלת גשם, the
    #: opening lines of the Musaf Amidah with their nikkud, and every English
    #: rubric on the page verbatim, down to "Bend knees at בָּרוּךְ".
    #:
    #: -fast, not plain kimi-k3, deliberately: the reasoning variant spent
    #: 16,000 tokens second-guessing individual vowel points on that same page
    #: and never reached an answer. Empty disables vision and falls back to
    #: looking the prayer up as text.
    vision_model: str = field(
        default_factory=lambda: os.environ.get("RABBAI_VISION_MODEL", "kimi-k3-fast")
    )
    #: Images are expensive in context — a page pair is ~3k tokens before a
    #: word is generated — but the answer itself is ordinarily short.
    max_tokens_vision: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_MAX_TOKENS_VISION", "4000"))
    )
    #: Ceiling on images per call, from the model catalog (kimi-k3: 20).
    max_images: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_MAX_IMAGES", "20"))
    )

    #: What a reasoning model's thinking looks like on screen.
    #:   line — one live line that rewrites itself, collapsing to a two-line
    #:          résumé once the answer starts. The default: you can see it is
    #:          working and roughly on what, and scrollback stays a transcript.
    #:   off  — a spinner and nothing else.
    #:   full — every reasoning token, dim, as it arrives.
    #: The reasoning is stored either way; this is only what is drawn.
    thinking: str = field(default_factory=_thinking)

    # --- Storage, all under RABBAI_HOME ---
    #: Where the state directory is. Everything below defaults inside it.
    home_dir: Path = field(default_factory=home)
    db_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RABBAI_DB", str(home() / "rabbai.db"))
        ).expanduser()
    )
    trainlog_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RABBAI_TRAINLOG", str(home() / "training.jsonl"))
        ).expanduser()
    )
    #: The student's own profile — who is being taught, and what they are
    #: working on. Written by `rabbi setup` and editable by hand; the package
    #: ships templates, not anybody's answers.
    profile_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RABBAI_PROFILE_DIR", str(home() / "profile"))
        ).expanduser()
    )
    #: Scans of a siddur, one folder per printed page. Not distributed with
    #: the program — the books are in copyright. See `siddur_page_images`.
    siddur_pages_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RABBAI_SIDDUR_PAGES", str(home() / "siddur-pages"))
        ).expanduser()
    )

    # --- Obsidian vault writer (optional) ---
    vault_path: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["RABBAI_VAULT"]).expanduser()
            if os.environ.get("RABBAI_VAULT")
            else None
        )
    )
    vault_subdir: str = field(
        default_factory=lambda: os.environ.get("RABBAI_VAULT_SUBDIR", "RabbAI")
    )

    # --- Telegram bot (optional) ---
    telegram_token: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_BOT_TOKEN", "")
    )
    telegram_chat_id: str = field(
        default_factory=lambda: os.environ.get("TELEGRAM_CHAT_ID", "")
    )

    # --- Sefaria ---
    sefaria_base: str = field(
        default_factory=lambda: os.environ.get(
            "SEFARIA_BASE", "https://www.sefaria.org/api"
        ).rstrip("/")
    )
    timezone: str = field(
        default_factory=lambda: os.environ.get("RABBAI_TZ", "America/New_York")
    )

    # --- Hebcal (candle lighting and havdalah) ---
    hebcal_base: str = field(
        default_factory=lambda: os.environ.get(
            "HEBCAL_BASE", "https://www.hebcal.com"
        ).rstrip("/")
    )
    #: Geonames id of the city the times are computed for. 5128581 = New York.
    #: Find others at https://www.geonames.org.
    geonameid: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_GEONAMEID", "5128581"))
    )
    #: Minutes before sunset to light candles. 18 is the near-universal custom;
    #: Jerusalem keeps 40.
    candle_minutes: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_CANDLE_MINUTES", "18"))
    )
    #: Minutes after sunset for havdalah. 0 means defer to Hebcal's default of
    #: three medium stars (roughly 50 minutes at this latitude).
    havdalah_minutes: int = field(
        default_factory=lambda: int(os.environ.get("RABBAI_HAVDALAH_MINUTES", "0"))
    )

    # --- Caches ---
    cache_dir: Path = field(
        default_factory=lambda: Path(
            os.environ.get("RABBAI_CACHE", str(home() / "cache"))
        ).expanduser()
    )

    # --- Server ---
    host: str = field(default_factory=lambda: os.environ.get("RABBAI_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("RABBAI_PORT", "5555")))
    debug: bool = field(default_factory=lambda: _bool("RABBAI_DEBUG", False))

    def model_for(self, tier: str) -> str:
        # A turn carrying a page image is a third tier: it has to go to a model
        # with eyes, whatever the router thought of the question. With no
        # vision model configured the deep model answers and never sees the
        # image — `show_page` is what keeps that from happening silently.
        if tier == "vision":
            return self.vision_model or self.model_deep
        return self.model_deep if tier == "deep" else self.model_ops

    def max_tokens_for(self, tier: str) -> int:
        if tier == "vision":
            return self.max_tokens_vision
        return self.max_tokens_deep if tier == "deep" else self.max_tokens_ops

    def validate(self) -> list[str]:
        """Return a list of human-readable configuration problems."""
        problems: list[str] = []
        if not self.api_key:
            problems.append(
                "No API key. Run `rabbi setup` to paste one, or export "
                "NEURALWATT_API_KEY."
            )
        if not (self.profile_dir / "student.md").exists():
            problems.append(
                "No profile yet — the teacher does not know who it is teaching. "
                "Run `rabbi setup`."
            )
        if self.vault_path and not self.vault_path.exists():
            problems.append(f"RABBAI_VAULT points at a missing path: {self.vault_path}")
        return problems


config = Config()
