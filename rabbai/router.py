"""Two-tier query router.

The original RabbAI split traffic between a deep model for theology and a
cheap one for operations. Same split here, different models: on NeuralWatt the
axis is *reasoning vs no reasoning*, and reasoning costs roughly 3x the energy
per call. So the router's job is to spend reasoning only where it earns its keep.

Mode always wins when it is unambiguous (learning is always deep, reminders are
always operational). Free-form chat is classified on content.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

DEEP = "deep"
OPS = "ops"

#: Modes whose tier is fixed regardless of what the text says.
MODE_TIERS: dict[str, str] = {
    "learning": DEEP,   # walking through a text — always the reasoning model
    "chat": None,       # classified on content
    "recap": OPS,
    "quiz": OPS,
    "reminder": OPS,
    "davening": DEEP,   # unpacking a prayer is the learning mode's work
}

# Substance: things that need the Rambam and the Alter Rebbe held in tension.
_DEEP_PATTERNS = [
    r"\bwhy\b", r"\bhow come\b", r"\bwhat does .{0,40}\bmean\b", r"\bexplain\b",
    r"\bmeaning\b", r"\bsoul\b", r"\bneshama\b", r"\bnefesh\b", r"\bgod\b",
    r"\bhashem\b", r"\bdivine\b", r"\binfinit", r"\bdeath\b", r"\bafterlife\b",
    r"\bgehinnom\b", r"\bgan eden\b", r"\bgilgul\b", r"\btechiyat\b",
    r"\bchosen(ness)?\b", r"\bjewish identity\b", r"\bfree will\b",
    r"\btzimtzum\b", r"\bsefir", r"\bkabbal", r"\btanya\b", r"\brambam\b",
    r"\bmaimonides\b", r"\bkuzari\b", r"\bchovos\b", r"\bchovot\b",
    r"\balter rebbe\b", r"\brashi\b", r"\bgemara\b", r"\btalmud\b",
    r"\bmishnah?\b", r"\bhalach", r"\bparsha\b", r"\bparashat\b", r"\btorah\b",
    r"\bpirkei avos?\b", r"\bavot\b", r"\bmitzv", r"\bteach me\b",
    r"\bwhat is the difference\b", r"\bhow should i (think|understand)\b",
    r"\bdisagree", r"\bcontradic", r"\bsephardi", r"\bchabad\b",
    # Davening. A question about a prayer is a question about a text, and the
    # siddur is the text he actually has in front of him every morning.
    #
    # Only names of liturgical *content* belong here. The bare verb ("daven"),
    # the word "prayer", and the service names are all just as likely to be a
    # log check ("did I daven?", "what time is mincha?") as a study question,
    # so they are left out — the generic study patterns above already catch
    # "explain davening" and "why do we pray".
    r"\bsiddur\b", r"\btefill", r"\bnusach\b", r"\bamidah?\b",
    r"\bshemoneh esrei\b", r"\bmodeh ani\b", r"\baleinu\b", r"\bkaddish\b",
    r"\bberach|\bbracha|\bberakh", r"\bhallel\b", r"\bkorbanos|\bkorbanot\b",
    r"\bpesukei\b", r"\bkavana|\bkavanah\b", r"\bkeva\b",
]

# Bookkeeping: state changes, logging, short factual lookups.
_OPS_PATTERNS = [
    r"\bremind me\b", r"\bset a reminder\b", r"\bschedule\b",
    r"\bwhat time\b", r"\bwhen is\b", r"\bdid i\b", r"\bmark\b",
    r"\blog\b", r"\bstreak\b", r"\bhow many days\b", r"\bprogress\b",
    r"\bstatus\b", r"\bwhat's next\b", r"\bwhats next\b", r"\bsummar",
    r"\brecap\b", r"\bquiz me\b", r"\bcheck ?in\b", r"\bdone\b",
    r"^\s*(yes|no|ok|okay|thanks|todah|toda)\b",
    # Prayer-log bookkeeping. These share vocabulary with the davening study
    # patterns, so they are matched explicitly: a second ops hit breaks the tie
    # that "did I daven today?" would otherwise lose to the deep tier.
    r"\bdid i (daven|pray|say|bentch|bench|lein)\b",
    r"\bwhat time is (mincha|maariv|shacharis|shacharit|davening)\b",
    r"\b(mark|log) (me )?(modeh|shema|avot|avos|amida|davening)\b",
    r"\bdavened?\b.{0,20}\b(today|yesterday|already)\b",
]

_DEEP_RE = [re.compile(p, re.IGNORECASE) for p in _DEEP_PATTERNS]
_OPS_RE = [re.compile(p, re.IGNORECASE) for p in _OPS_PATTERNS]

#: Anything longer than this is treated as substantive by default.
_LONG_QUERY_WORDS = 25


@dataclass
class Routing:
    tier: str
    reason: str

    @property
    def is_deep(self) -> bool:
        return self.tier == DEEP


def classify(text: str, mode: str = "chat") -> Routing:
    """Pick a tier for this turn."""
    fixed = MODE_TIERS.get(mode)
    if fixed:
        return Routing(fixed, f"mode={mode} is always {fixed}")

    stripped = (text or "").strip()
    if not stripped:
        return Routing(OPS, "empty input")

    deep_hits = sum(1 for r in _DEEP_RE if r.search(stripped))
    ops_hits = sum(1 for r in _OPS_RE if r.search(stripped))

    # A Hebrew or Aramaic word in the question is a strong signal that the
    # answer needs to handle the language, not just the idea.
    has_hebrew = bool(re.search(r"[֐-׿]", stripped))
    if has_hebrew:
        deep_hits += 2

    word_count = len(stripped.split())

    if deep_hits and deep_hits >= ops_hits:
        return Routing(DEEP, f"substantive signals={deep_hits}")
    if ops_hits > deep_hits:
        return Routing(OPS, f"operational signals={ops_hits}")
    if word_count >= _LONG_QUERY_WORDS:
        return Routing(DEEP, f"long question ({word_count} words)")
    if stripped.endswith("?") and word_count > 6:
        return Routing(DEEP, "open question")
    return Routing(OPS, "short and unremarkable")
