"""NeuralWatt client — OpenAI-compatible chat completions with energy accounting.

Two things make this provider different from a plain OpenAI-compatible endpoint,
and both are handled here:

1. The GLM-5.2 family is a *reasoning* model. Deltas arrive on two separate
   channels: `reasoning` (the model thinking) and `content` (the answer). A
   naive client that only reads `content` sees nothing until reasoning finishes,
   and with a small `max_tokens` sees `content: null` and `finish_reason:
   "length"` — the budget was spent entirely on reasoning. The `-short` variants
   skip reasoning altogether.

2. Non-streaming responses carry an `energy` object (joules, watts, gCO2eq).
   Streaming responses do not. We surface it wherever it exists, because on an
   energy-priced API that is the cost signal.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import requests

from .config import Config, config as default_config

#: How many times to wait out a 429 before giving up, and the ceiling on any
#: single wait. Four attempts covers a queue three deep on a preview model.
RATE_LIMIT_RETRIES = 4
RATE_LIMIT_MAX_WAIT = 30.0


class LLMError(RuntimeError):
    """Raised when the upstream API fails or returns something unusable."""


def _retry_after(resp: Any, attempt: int) -> float:
    """How long the provider wants us to wait, or an exponential fallback.

    The hint comes back in the error body (`retry_after`) and, on some paths,
    in the `Retry-After` header; both are honoured, and each further attempt
    doubles whatever was asked for, as the API's own retry strategy specifies.
    """
    wait = 0.0
    try:
        wait = float((resp.json().get("error") or {}).get("retry_after") or 0.0)
    except (ValueError, AttributeError, TypeError):
        pass
    if not wait:
        try:
            wait = float(resp.headers.get("Retry-After") or 0.0)
        except (ValueError, TypeError, AttributeError):
            wait = 0.0
    return (wait or 1.0) * (2 ** attempt)


@dataclass
class Energy:
    """Energy accounting from a single completion."""

    joules: float = 0.0
    kwh: float = 0.0
    avg_watts: float = 0.0
    duration_seconds: float = 0.0
    carbon_g: float = 0.0

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "Energy":
        if not payload:
            return cls()
        return cls(
            joules=float(payload.get("energy_joules") or 0.0),
            kwh=float(payload.get("energy_kwh") or 0.0),
            avg_watts=float(payload.get("avg_power_watts") or 0.0),
            duration_seconds=float(payload.get("duration_seconds") or 0.0),
            carbon_g=float(payload.get("carbon_g_co2eq") or 0.0),
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "joules": self.joules,
            "kwh": self.kwh,
            "avg_watts": self.avg_watts,
            "duration_seconds": self.duration_seconds,
            "carbon_g": self.carbon_g,
        }


@dataclass
class Completion:
    """A finished (non-streaming) completion."""

    content: str
    reasoning: str = ""
    model: str = ""
    tier: str = ""
    finish_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    energy: Energy = field(default_factory=Energy)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


def _messages_payload(
    system: str, messages: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    if system:
        payload.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role", "user")
        if role not in {"user", "assistant", "system", "tool"}:
            role = "user"
        entry: dict[str, Any] = {"role": role, "content": m.get("content", "")}
        # A tool round trip only replays correctly if the assistant's request
        # and the tool's answer keep their linking ids.
        if role == "assistant" and m.get("tool_calls"):
            entry["tool_calls"] = m["tool_calls"]
        if role == "tool":
            entry["tool_call_id"] = m.get("tool_call_id", "")
        payload.append(entry)
    return payload


def _merge_tool_call_deltas(
    calls: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]
) -> None:
    """Fold streamed `tool_calls` fragments into `calls`, keyed by index.

    The provider sends the id and name once, then the JSON arguments in
    pieces across later chunks, so arguments accumulate and everything else
    is set on first sight.
    """
    for delta in deltas:
        idx = delta.get("index", 0)
        call = calls.setdefault(idx, {"id": "", "type": "function",
                                      "function": {"name": "", "arguments": ""}})
        if delta.get("id"):
            call["id"] = delta["id"]
        if delta.get("type"):
            call["type"] = delta["type"]
        fn = delta.get("function") or {}
        if fn.get("name"):
            call["function"]["name"] = fn["name"]
        if fn.get("arguments"):
            call["function"]["arguments"] += fn["arguments"]


def _encode_image(path: Path) -> str:
    """Read an image file and return a base64 data URL."""
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    ext = path.suffix.lower()
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(ext, "image/png")
    return f"data:{mime};base64,{b64}"


def _build_vision_message(
    text: str, images: list[Path]
) -> dict[str, Any]:
    """Build a user message with mixed text + image content parts."""
    if not images:
        return {"role": "user", "content": text}
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for img in images:
        parts.append({
            "type": "image_url",
            "image_url": {"url": _encode_image(img)},
        })
    return {"role": "user", "content": parts}


#: Printed pages that a scan set is expected to cover. The index below runs
#: past 587 because the book does; the scans are what stop there.
SIDDUR_FIRST_PAGE = 4
SIDDUR_LAST_PAGE = 587

#: Where each prayer starts in the Siddur Tehillat Hashem (Nusach Ari, Kehot
#: 2002), as (printed page, title, extra names it is asked for by).
#:
#: Transcribed from the book's own table of contents — the five contents pages
#: scanned into `siddur-pages/front-matter/` — and not from memory. The
#: previous version of this table was written from memory and was wrong nearly
#: everywhere it mattered: the Shema at 79 (that is Kaddish D'Rabbanan), the
#: Amidah at 257 (Minchah for Shabbat), Birkat Hamazon at 355 (Tefillat
#: Geshem, the prayer for rain). /look sent you to the wrong page of your own
#: siddur and the rabbi then talked about whatever was on it.
#:
#: Page numbers here are the ones printed on the page, which is also how the
#: scans are filed — verified against pages 19, 20, 22 and 355.
#:
#: Entries past 587 are in the book but not in the scan set; they are listed
#: anyway so that /look can say where to turn in the physical siddur.
SIDDUR_CONTENTS: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (2, "The Aleph Beit", ("alef beis", "aleph bet")),
    (4, "Prayers for Young Children", ("children's prayers",)),
    # --- morning ---
    (5, "Upon Arising", ("modeh ani", "moda ani", "netilat yadayim")),
    (5, "Morning Blessings", ("birchot hashachar", "birkot hashachar")),
    (9, "Order of Putting on the Tzitzit", ("tzitzit", "tzitzis")),
    (10, "Order of Putting on the Tallit", ("tallit", "tallis")),
    (11, "Order of Putting on the Tefillin", ("tefillin", "tefilin")),
    (12, "Morning Prayer", ("shacharit", "shacharis", "tefillat hashachar")),
    (13, "Korbanot", ("korbanot", "korbanos", "the offerings")),
    (19, "Ketoret", ("pitum haketoret", "incense offering", "ketores")),
    (22, "Ana BeKoach", ("ana b'koach", "ana bechoach", "forty-two letter name")),
    (26, "Kaddish D'Rabbanan", ("kaddish derabbanan",)),
    # --- weekday shacharit ---
    (27, "Hodu", ()),
    (30, "Verses of Praise", ("pesukei dezimrah", "pesukei d'zimrah", "ashrei")),
    (39, "Barchu", ("borchu",)),
    (39, "Blessings of the Shema", ("birchot kriat shema",)),
    (42, "The Shema", ("shema", "kriat shema", "shma")),
    (45, "The Amidah", ("amidah", "shemoneh esrei", "shmoneh esrei")),
    (54, "Confession/Tachnun", ("tachnun", "tachanun", "viduy")),
    (61, "Order of the Torah Reading", ("torah reading", "kriat hatorah")),
    (71, "Song of the Day", ("shir shel yom",)),
    (77, "Mourner's Kaddish", ("kaddish yatom",)),
    (78, "Ein Kelokeinu", ("ein keloheinu",)),
    (80, "Aleinu", ("aleinu leshabeach",)),
    (82, "Rabeinu Tam's Tefillin", ("rabbeinu tam", "rabeinu tam")),
    (84, "Six Remembrances", ("shesh zechirot",)),
    # --- blessings ---
    (85, "Prayer for Travelers", ("tefillat haderech", "travellers prayer")),
    (86, "Blessings for Various Occasions", ("brachot", "blessings")),
    (88, "Blessing After a Meal", ("birkat hamazon", "grace after meals",
                                  "bentching", "benching")),
    (96, "Blessing After Certain Foods", ("bracha achrona", "al hamichya")),
    (97, "Additions After a Circumcision", ("harachaman brit milah",)),
    (98, "Sheva Berachot", ("sheva brachot", "seven blessings")),
    # --- weekday minchah and maariv ---
    (99, "Minchah for Weekdays", ("minchah", "mincha")),
    (99, "Korbanot/Ketoret for Minchah", ("minchah korbanot",)),
    (101, "Ashrei for Minchah", ("minchah ashrei",)),
    (118, "Maariv for Weekdays", ("maariv", "arvit", "barchu for maariv")),
    (136, "Counting the Omer", ("sefirat haomer", "omer")),
    (141, "Prayer Before Retiring at Night", ("bedtime shema", "kriat shema al hamitah",
                                             "hamitah", "krias shema al hamita")),
    # --- shabbat and festivals ---
    (148, "Minchah for Friday", ("erev shabbat minchah",)),
    (152, "Blessings for Candle Lighting", ("candle lighting", "hadlakat nerot")),
    (154, "Kabbalat Shabbat", ("welcoming the shabbat", "lecha dodi")),
    (161, "Maariv for Shabbat and Festivals", ("shabbat maariv",)),
    (176, "Hymns for Friday Evening", ("shalom aleichem", "eishet chayil")),
    (178, "Kiddush for Friday Evening", ("friday night kiddush", "kiddush leil shabbat")),
    (181, "Shacharit for Shabbat and Festivals", ("shabbat shacharit", "shabbat hodu")),
    (191, "Verses of Praise for Shabbat", ("shabbat pesukei dezimrah",)),
    (203, "Blessings of the Shema for Shabbat", ("shabbat barchu",)),
    (207, "The Shema for Shabbat", ("shema for shabbat", "shabbat shema")),
    (211, "The Amidah for Shabbat", ("shabbat amidah", "amidah for shabbat")),
    (218, "Song of the Day for Shabbat", ()),
    (222, "Order of the Torah Reading for Shabbat", ("shabbat torah reading",)),
    (228, "Blessings of the Haftarah", ("haftarah", "haftorah")),
    (230, "Yekum Purkan", ("yakum purkan",)),
    (231, "Blessing for the New Month", ("birkat hachodesh", "rosh chodesh blessing")),
    (234, "Musaf for Shabbat", ("shabbat musaf",)),
    (242, "Ein Kelokeinu for Shabbat", ("shabbat ein kelokeinu",)),
    (244, "Aleinu for Shabbat", ("shabbat aleinu",)),
    (248, "Kiddush for Shabbat Day", ("day kiddush", "kiddush yom shabbat")),
    (250, "Minchah for Shabbat", ("shabbat minchah",)),
    (270, "Order of the Seudah Shelishit", ("seudah shlishit", "third meal")),
    (271, "Pirkei Avot", ("pirkei avos", "ethics of the fathers", "avot")),
    (296, "Havdalah", ("havdala", "motzei shabbat")),
    (301, "Sanctification of the Moon", ("kiddush levanah", "kiddush levana")),
    (306, "Order of the Taking of the Lulav", ("lulav", "arba minim")),
    (307, "Hallel", ("hallel hagadol",)),
    # --- rosh chodesh and festivals ---
    (313, "Musaf for Weekday Rosh Chodesh", ("rosh chodesh musaf", "rosh chodesh")),
    (319, "Musaf for Shabbat Rosh Chodesh", ()),
    (327, "Eruv Tavshilin/Chatzerot", ("eruv tavshilin", "eruv chatzerot")),
    (328, "Eruv Techumin", ()),
    (329, "Kiddush for Festival Evenings", ("yom tov kiddush",)),
    (331, "Amidah for Festivals", ("festival amidah", "yom tov amidah")),
    (337, "Yizkor", ("hazkarat neshamot",)),
    (339, "Musaf for Festivals and Chol Hamoed", ("chol hamoed musaf", "yom tov musaf")),
    (351, "The Priestly Blessing", ("birkat kohanim", "duchaning", "nesiat kapayim")),
    (353, "Prayer for Dew", ("tefillat tal", "tal")),
    (355, "Prayer for Rain", ("tefillat geshem", "geshem")),
    (357, "Kiddush for Festival Days", ("yom tov day kiddush",)),
    (358, "Annulment of Vows", ("hatarat nedarim", "erev rosh hashanah")),
    (360, "Kiddush for Rosh Hashanah", ("rosh hashanah kiddush", "rosh hashanah")),
    (362, "Kapparot", ("kaparot", "erev yom kippur")),
    (363, "Viduy/Al Chayt", ("al chet", "yom kippur confession")),
    (368, "Hoshanot", ("hoshana", "sukkot", "succot", "hoshana rabbah")),
    (383, "Hakafot for Simchat Torah", ("hakafot", "simchat torah", "shemini atzeret")),
    (389, "Kindling of the Chanukah Lights", ("chanukah", "hanukkah", "menorah")),
    (390, "Reading of the Megillah", ("purim", "megillah", "megillat esther")),
    (391, "Nassi", ("nasi", "month of nissan", "nissan")),
    (398, "Haggadah for Shabbat Hagadol", ("shabbat hagadol", "haggadah")),
    (406, "Order of the Search for Chametz", ("bedikat chametz", "chametz")),
    (407, "Order of the Passover Offering", ("korban pesach", "pesach", "passover")),
    # --- fast days ---
    (409, "Selichot", ("slichot", "public fast days", "fast days")),
    (410, "Selichot for Monday-Thursday-Monday", ("bahab",)),
    (427, "Selichot for the Tenth of Tevet", ("asara b'tevet", "tenth of tevet")),
    (434, "Selichot for the Fast of Esther", ("taanit esther", "fast of esther")),
    (441, "Selichot for the Seventeenth of Tammuz", ("shiva asar b'tammuz",)),
    (453, "Selichot for Children's Illness", ()),
    (454, "The Long Avinu Malkeinu", ("avinu malkeinu",)),
    # --- lifecycle ---
    (457, "Blessings of the Betrothal and Marriage Ceremonies",
     ("kiddushin", "betrothal", "marriage", "chuppah", "wedding")),
    (458, "Order of a Circumcision", ("brit milah", "bris", "circumcision")),
    (460, "Order of the Redemption of a First-Born Son", ("pidyon haben",)),
    (461, "Mishnayot for a Mourner", ("mishnayot", "mourner", "aveilut")),
    (466, "Keil Malei Rachamim", ("el malei rachamim",)),
    # --- back matter ---
    (467, "Index for Torah Readings", ("torah readings index",)),
    (527, "List of the Chabad Custom for Haftarot", ("haftarot list",)),
    (564, "Seder Hachnasat Shabbat", ("hachnasat shabbat",)),
    (566, "Major Laws for Shabbat", ("shabbat laws",)),
    (567, "Two Letters by the Alter Rebbe", ("alter rebbe letters",)),
    (570, "Rulings by the Alter Rebbe", ("piskei hasiddur",)),
    (582, "Verses for People's Names", ("pesukim for names", "name verse")),
    (586, "Selected Laws and Customs", ("laws and customs", "halachot uminhagim")),
    (618, "Order of Prayers for Special Days", ("special days",)),
    (622, "Transliterations", ("transliteration",)),
    (639, "Illustrations", ()),
)

#: Flat name → page, which is what the tools and the CLI want. Titles and
#: aliases both resolve; the first entry wins where two sections share a name.
SIDDUR_INDEX: dict[str, int] = {}
for _page, _title, _aliases in SIDDUR_CONTENTS:
    for _name in (_title.lower(), *_aliases):
        SIDDUR_INDEX.setdefault(_name, _page)
del _page, _title, _aliases, _name


def siddur_lookup(query: str) -> int | None:
    """Find a page number by prayer name. Returns None if no match.

    Exact names win outright. Failing that the longest name that the query
    contains — or that contains the query — wins, which is what keeps "the
    amidah for shabbat please" off page 45 and on page 211. The old rule took
    the first dictionary entry that overlapped at all, so a query naming two
    prayers, or merely containing a short name inside a longer word, resolved
    to whichever happened to be declared first.
    """
    q = " ".join(query.strip().lower().split())
    if not q:
        return None
    if q in SIDDUR_INDEX:
        return SIDDUR_INDEX[q]

    best: tuple[int, int] | None = None  # (length of the matched name, page)
    for name, page in SIDDUR_INDEX.items():
        if _contains_words(q, name) or _contains_words(name, q):
            score = len(name)
            if best is None or score > best[0]:
                best = (score, page)
    return best[1] if best else None


def _contains_words(haystack: str, needle: str) -> bool:
    """Whether `needle` appears in `haystack` on whole-word boundaries.

    Without the boundaries "tal" matches "tallit" and the prayer for dew comes
    back for a question about a prayer shawl.
    """
    start = haystack.find(needle)
    while start != -1:
        before = start == 0 or not haystack[start - 1].isalnum()
        end = start + len(needle)
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            return True
        start = haystack.find(needle, start + 1)
    return False


def siddur_pages_dir(cfg: Config | None = None) -> Path:
    """Where page scans are looked for.

    The scans are not part of this program and are not distributed with it:
    the Siddur Tehillat Hashem is in copyright, and so is every other siddur
    worth photographing. Point `RABBAI_SIDDUR_PAGES` at scans of a book you
    own, laid out as `page-0042/he.png` and `page-0042/en.png`, and /page will
    use them. Without it, /page falls back to finding the text on Sefaria and
    telling you which page to open in your own copy — which is the whole point
    of keeping the index of page numbers around.
    """
    return (cfg or default_config).siddur_pages_dir


def siddur_pages_available(cfg: Config | None = None) -> bool:
    """Whether any scans are actually on this machine."""
    return siddur_pages_dir(cfg).is_dir()


def siddur_page_images(page: int, cfg: Config | None = None) -> list[Path]:
    """Return the Hebrew + English image paths for a given printed page number."""
    if page < SIDDUR_FIRST_PAGE or page > SIDDUR_LAST_PAGE:
        raise ValueError(
            f"Only pages {SIDDUR_FIRST_PAGE}–{SIDDUR_LAST_PAGE} are expected "
            f"in a scan set (the book itself runs to 645), and {page} is "
            f"outside that"
        )
    root = siddur_pages_dir(cfg)
    if not root.is_dir():
        raise FileNotFoundError(
            f"No siddur scans at {root}. Set RABBAI_SIDDUR_PAGES to a "
            f"folder of page-NNNN/he.png images from a siddur you own, or "
            f"leave it unset and the text will be looked up instead."
        )
    folder = root / f"page-{page:04d}"
    images = []
    for name in ("he.png", "en.png"):
        p = folder / name
        if p.exists():
            images.append(p)
    if not images:
        raise FileNotFoundError(f"No images found at {folder}")
    return images


class NeuralWattClient:
    """Thin, dependency-light client for the NeuralWatt chat-completions API."""

    def __init__(self, cfg: Config | None = None, session: requests.Session | None = None):
        self.cfg = cfg or default_config
        self.session = session or requests.Session()

    # -- internals ---------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        if not self.cfg.api_key:
            raise LLMError(
                "No API key. Run `rabbi setup` to paste one, or export "
                "NEURALWATT_API_KEY."
            )
        return {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }

    def _body(
        self,
        tier: str,
        system: str,
        messages: list[dict[str, str]],
        stream: bool,
        max_tokens: int | None,
        temperature: float | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        body = {
            "model": self.cfg.model_for(tier),
            "messages": _messages_payload(system, messages),
            "max_tokens": max_tokens or self.cfg.max_tokens_for(tier),
            "temperature": (
                self.cfg.temperature if temperature is None else temperature
            ),
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
            # "none" keeps the schemas in the prompt while forbidding a call.
            # Dropping `tools` entirely instead makes GLM emit raw
            # `<tool_call>…</tool_call>` markup as if it were prose.
            body["tool_choice"] = "none" if tool_choice == "none" else "auto"
        return body

    def _post(self, body: dict[str, Any], *, stream: bool, timeout) -> Any:
        """POST a completion, waiting out the provider's concurrency limit.

        The preview models are capped on *simultaneous* requests rather than
        on requests per minute — Kimi K3 allows three — and the 429 that comes
        back says how long to wait and asks for exponential backoff. Loading
        several siddur pages at once, or a tool round arriving while another
        turn is still streaming, is enough to hit it, and a hard failure there
        would read as "the rabbi is broken" rather than "wait a second".
        """
        delay = 0.0
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            if delay:
                time.sleep(delay)
            try:
                resp = self.session.post(
                    f"{self.cfg.base_url}/chat/completions",
                    headers=self._headers(),
                    json=body,
                    timeout=timeout,
                    stream=stream,
                )
            except requests.RequestException as exc:  # network-level failure
                raise LLMError(f"NeuralWatt request failed: {exc}") from exc

            if resp.status_code != 429 or attempt == RATE_LIMIT_RETRIES:
                return resp
            delay = min(_retry_after(resp, attempt), RATE_LIMIT_MAX_WAIT)
        raise AssertionError("unreachable")  # pragma: no cover

    # -- public API --------------------------------------------------------

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str = "",
        tier: str = "ops",
        max_tokens: int | None = None,
        temperature: float | None = None,
        images: list[Path] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> Completion:
        """Run a blocking completion and return the full result."""
        if images:
            messages = list(messages)
            last = messages[-1] if messages else {"role": "user", "content": ""}
            if last.get("role") == "user":
                messages[-1] = _build_vision_message(
                    last.get("content", ""), images
                )
            else:
                messages.append(_build_vision_message("", images))
        body = self._body(tier, system, messages, False, max_tokens, temperature, tools)
        resp = self._post(body, stream=False, timeout=self.cfg.request_timeout)

        if resp.status_code >= 400:
            raise LLMError(
                f"NeuralWatt returned {resp.status_code}: {resp.text[:500]}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError(f"NeuralWatt returned non-JSON: {resp.text[:300]}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"NeuralWatt returned no choices: {json.dumps(data)[:300]}")

        message = choices[0].get("message") or {}
        usage = data.get("usage") or {}
        return Completion(
            # `content` is null when the whole budget went to reasoning.
            content=(message.get("content") or "").strip(),
            reasoning=(message.get("reasoning") or "").strip(),
            model=data.get("model", ""),
            tier=tier,
            finish_reason=choices[0].get("finish_reason") or "",
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            energy=Energy.from_payload(data.get("energy")),
            tool_calls=list(message.get("tool_calls") or []),
        )

    def stream(
        self,
        messages: list[dict[str, Any]],
        *,
        system: str = "",
        tier: str = "deep",
        max_tokens: int | None = None,
        temperature: float | None = None,
        images: list[Path] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> Iterator[dict[str, Any]]:
        """Yield events as the model generates.

        Event shapes:
            {"type": "reasoning", "text": ...}   model is thinking
            {"type": "content",   "text": ...}   answer tokens
            {"type": "tool_calls", "calls": [...]}  it wants to use a tool
            {"type": "done", "usage": {...}, "finish_reason": ..., "model": ...}
        """
        if images:
            messages = list(messages)
            last = messages[-1] if messages else {"role": "user", "content": ""}
            if last.get("role") == "user":
                messages[-1] = _build_vision_message(
                    last.get("content", ""), images
                )
            else:
                messages.append(_build_vision_message("", images))
        body = self._body(tier, system, messages, True, max_tokens, temperature,
                          tools, tool_choice)
        resp = self._post(body, stream=True, timeout=(10, 30))

        if resp.status_code >= 400:
            raise LLMError(
                f"NeuralWatt returned {resp.status_code}: {resp.text[:500]}"
            )

        usage: dict[str, Any] = {}
        finish_reason = ""
        model = self.cfg.model_for(tier)
        tool_calls: dict[int, dict[str, Any]] = {}

        try:
            for raw in resp.iter_lines(decode_unicode=True):
                if not raw:
                    continue
                if not raw.startswith("data:"):
                    continue
                payload = raw[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue  # keepalive or partial frame

                model = chunk.get("model") or model
                if chunk.get("usage"):
                    usage = chunk["usage"]

                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    # Reasoning and content are distinct channels — keep them apart
                    # so the UI can show thinking without polluting the transcript.
                    if delta.get("reasoning"):
                        yield {"type": "reasoning", "text": delta["reasoning"]}
                    if delta.get("content"):
                        yield {"type": "content", "text": delta["content"]}
                    if delta.get("tool_calls"):
                        _merge_tool_call_deltas(tool_calls, delta["tool_calls"])
        except requests.RequestException as exc:
            raise LLMError(f"NeuralWatt stream interrupted: {exc}") from exc

        if tool_calls:
            # Emitted before "done" so a caller can run the tools and continue
            # the same turn rather than treating it as a finished answer.
            yield {
                "type": "tool_calls",
                "calls": [tool_calls[i] for i in sorted(tool_calls)],
            }

        yield {
            "type": "done",
            "usage": usage,
            "finish_reason": finish_reason,
            "model": model,
            "tier": tier,
        }

    def list_models(self) -> list[str]:
        """Return the live model catalog (used by the /api/health check)."""
        try:
            resp = self.session.get(
                f"{self.cfg.base_url}/models",
                headers=self._headers(),
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise LLMError(f"Could not list models: {exc}") from exc
        return [m.get("id", "") for m in (resp.json().get("data") or [])]


client = NeuralWattClient()
