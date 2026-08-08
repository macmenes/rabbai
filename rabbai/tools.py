"""Tools the rabbi can call.

Until now the system prompt told the model it had the whole siddur and gave it
no way to reach any of it. So it did what a model does when it is told it can
do something it cannot: it said "let me pull up that page" and stopped. These
are the handles that make that sentence true.

Nothing here reads the page *images*. The conversational model is text-only,
and the one vision model on the provider transcribed page 22's Ana BeKoach as
`אָנָּא בְּבַחְנָא מִינָךְ` — close enough to look right and wrong enough to
mislead. Sefaria has the same prayer correctly vocalized in both nusachim, so
that is where these tools go instead.

Each tool returns plain text destined for a `tool` message, plus a short
`note` the CLI prints so the user can see what the rabbi actually did.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .llm import SIDDUR_INDEX, siddur_lookup
from .sefaria import SefariaError, sefaria as default_sefaria

#: Cap on how much text one tool call may put back into the context. A search
#: that returns forty vocalized paragraphs would crowd out the conversation.
MAX_RESULT_CHARS = 6000


@dataclass
class ToolResult:
    text: str
    note: str = ""


SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_torah",
            "description": (
                "Full-text search across Sefaria: Tanakh, Talmud, halachic works, "
                "and the siddurim. Use this to find a prayer, verse, or passage "
                "when you do not already know its exact reference — searching a "
                "few words of the Hebrew is the most reliable way. Liturgy is "
                "often filed under a section name nobody would guess (Ana BeKoach "
                "sits under 'Weekday Shacharit, Incense Offering'), so search "
                "rather than assuming a reference. Results come back vocalized, "
                "and the same prayer usually appears in several nusachim, which "
                "is what lets you compare the Sephardic and Chassidic versions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "The prayer's English name ('Ana BeKoach', "
                            "'Modeh Ani') or a topic. Known prayer names are "
                            "resolved to their Hebrew opening words for you, "
                            "so prefer the name — only pass Hebrew if you are "
                            "quoting it from a tool result, never from memory."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "How many results (default 8, max 20).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text",
            "description": (
                "Read the full Hebrew and English of an exact Sefaria reference, "
                "e.g. 'Deuteronomy 11:26-12:10', 'Pirkei Avot 4:1', or a ref "
                "returned by search_torah. Use after search_torah when you need "
                "more than the snippet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ref": {"type": "string", "description": "A Sefaria reference."},
                    "with_rashi": {
                        "type": "boolean",
                        "description": "Also fetch Rashi on it. Chumash only.",
                    },
                },
                "required": ["ref"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "siddur_page",
            "description": (
                "Find which printed page of the Siddur Tehillat Hashem "
                "(Nusach Ari, Kehot 2002) a prayer is on, so the physical copy "
                "can be opened to it. You cannot see the page yourself — this "
                "returns a page number only. Get the text from search_torah."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prayer": {
                        "type": "string",
                        "description": "Prayer name, e.g. 'shema', 'birkat hamazon'.",
                    }
                },
                "required": ["prayer"],
            },
        },
    },
]


#: Prayer name (however it is transliterated) -> the Hebrew opening words.
#:
#: This table exists because the model cannot reliably *type* Hebrew. Asked to
#: search for Ana BeKoach it produced "אנא בכח גדלת ימינך תיר" — letters
#: dropped from גְּדוּלַת and תַּתִּיר — which matches nothing, so it searched
#: again, and again, until the round budget was gone. Searching by an English
#: name is something it does get right, so the transliteration is resolved
#: here instead of being left to generation.
PRAYER_INCIPITS: dict[str, str] = {
    "ana bekoach": "אנא בכח גדולת ימינך",
    "ana bkoach": "אנא בכח גדולת ימינך",
    "ana bechoach": "אנא בכח גדולת ימינך",
    "modeh ani": "מודה אני לפניך מלך חי וקים",
    "shema": "שמע ישראל יי אלהינו יי אחד",
    "vahavta": "ואהבת את יי אלהיך",
    "ashrei": "אשרי יושבי ביתך",
    "aleinu": "עלינו לשבח לאדון הכל",
    "adon olam": "אדון עולם אשר מלך",
    "yigdal": "יגדל אלהים חי וישתבח",
    "kaddish": "יתגדל ויתקדש שמה רבא",
    "kedusha": "נקדש את שמך בעולם",
    "birkat hamazon": "ברוך אתה יי אלהינו מלך העולם הזן את העולם",
    "hallel": "הללו את יי כל גוים",
    "lecha dodi": "לכה דודי לקראת כלה",
    "shalom aleichem": "שלום עליכם מלאכי השרת",
    "eshet chayil": "אשת חיל מי ימצא",
    "kol nidrei": "כל נדרי ואסרי",
    "avinu malkeinu": "אבינו מלכנו חטאנו לפניך",
    "ashamnu": "אשמנו בגדנו גזלנו",
    "al chet": "על חטא שחטאנו לפניך",
    "ketoret": "אתה הוא יי אלהינו שהקטירו אבותינו",
    "pitum haketoret": "פטום הקטרת",
    "korbanot": "ויקרא אל משה וידבר יי אליו",
    "modim": "מודים אנחנו לך",
    "sim shalom": "שים שלום טובה וברכה",
    "hashkiveinu": "השכיבנו יי אלהינו לשלום",
    "maoz tzur": "מעוז צור ישועתי",
    "anim zemirot": "אנעים זמירות ושירים אארוג",
    "nishmat": "נשמת כל חי תברך את שמך",
    "baruch sheamar": "ברוך שאמר והיה העולם",
    "yishtabach": "ישתבח שמך לעד מלכנו",
    "hodu": "הודו ליי קראו בשמו",
    "az yashir": "אז ישיר משה ובני ישראל",
    "sefirat haomer": "הנני מוכן ומזמן לקים מצות עשה של ספירת העמר",
    "tashlich": "מי אל כמוך נשא עון",
    "vidui": "אלהינו ואלהי אבותינו תבא לפניך תפלתנו",
}


def resolve_query(query: str) -> tuple[str, str]:
    """Turn what the model asked for into what Sefaria should be asked.

    Returns (query to send, note about any substitution). A Hebrew query is
    passed straight through — if the model managed Hebrew, trust it.
    """
    q = query.strip()
    if any("֐" <= ch <= "׿" for ch in q):
        return q, ""

    key = q.lower().strip("?.!,\"' ")
    key = key.replace("'", "").replace("’", "").replace("-", " ")
    key = " ".join(key.split())
    for prefix in ("the ", "prayer ", "tefillah ", "tefilla "):
        if key.startswith(prefix):
            key = key[len(prefix):]

    if key in PRAYER_INCIPITS:
        return PRAYER_INCIPITS[key], f"{q} → {PRAYER_INCIPITS[key]}"
    for name, incipit in PRAYER_INCIPITS.items():
        if name in key or key in name:
            return incipit, f"{q} → {incipit}"
    return q, ""


def _truncate(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "\n…(truncated)"


def _search_torah(args: dict[str, Any], texts) -> ToolResult:
    query = (args.get("query") or "").strip()
    if not query:
        return ToolResult("No query given.", "search: (empty)")
    limit = max(1, min(int(args.get("limit") or 8), 20))
    query, substitution = resolve_query(query)

    try:
        hits = texts.search(query, limit=limit)
        # A long exact phrase matches nothing in Sefaria's index — the model
        # tends to paste a whole line, e.g. the full first verse of Ana
        # BeKoach. Shortening to the opening words is what a person would do
        # on getting no results, so do it rather than reporting failure.
        if not hits and len(query.split()) > 3:
            short = " ".join(query.split()[:3])
            hits = texts.search(short, limit=limit)
            if hits:
                substitution = f"{query[:28]}… → {short}"
                query = short
    except SefariaError as exc:
        return ToolResult(f"Search failed: {exc}", f"search failed: {query}")

    if not hits:
        return ToolResult(
            f"No results for {query!r}. Do not retype the Hebrew from memory — "
            f"search the prayer's English name instead (e.g. 'Ana BeKoach', "
            f"'Modeh Ani') and it will be resolved for you.",
            f"search: {query} — nothing",
        )

    # Same ref comes back once per version; keep the distinct ones.
    lines, seen = [], set()
    for hit in hits:
        key = (hit["ref"], hit["text"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- {hit['ref']}\n  {hit['text']}")

    # The text below is the real vocalized liturgy. Saying so matters: left to
    # itself the model treated a good result as a lead to chase, searched again
    # with Hebrew it had half-remembered ("גדלת" for "גְּדוּלַת"), and burned
    # the round budget. The instruction is what stops that.
    header = (
        f"Results for {query!r}. This is the authoritative vocalized text — "
        f"quote it directly and do not search again for the same passage:\n\n"
    )
    return ToolResult(
        _truncate(header + "\n".join(lines)),
        (f"searched: {substitution}" if substitution else f"searched: {query}")
        + f" — {len(lines)} sources",
    )


def _read_text(args: dict[str, Any], texts) -> ToolResult:
    ref = (args.get("ref") or "").strip()
    if not ref:
        return ToolResult("No reference given.", "read: (empty)")

    try:
        passage = texts.text(ref)
    except SefariaError as exc:
        return ToolResult(f"Could not read {ref!r}: {exc}", f"read failed: {ref}")

    if passage.is_empty:
        return ToolResult(
            f"Nothing found at {ref!r}. Use search_torah to find the right ref.",
            f"read: {ref} — empty",
        )

    body = passage.as_context()
    note = f"read: {passage.ref}"

    if args.get("with_rashi"):
        try:
            rashi = texts.rashi_on(ref)
            if not rashi.is_empty:
                body += "\n\nRashi:\n" + rashi.as_context(limit=12)
                note += " + Rashi"
        except SefariaError:
            pass

    return ToolResult(_truncate(body), note)


def _siddur_page(args: dict[str, Any], texts) -> ToolResult:
    prayer = (args.get("prayer") or "").strip()
    if not prayer:
        return ToolResult("No prayer named.", "siddur page: (empty)")

    page = siddur_lookup(prayer)
    if page is None:
        known = ", ".join(sorted(set(SIDDUR_INDEX))[:12])
        return ToolResult(
            f"No page indexed for {prayer!r}. Indexed prayers include: {known}.",
            f"siddur page: {prayer} — not indexed",
        )
    return ToolResult(
        f"{prayer} is on page {page} of Siddur Tehillat Hashem. This tool "
        f"gives you the page number, not the page: unless a scan was attached "
        f"to this turn you cannot see it, so quote the text from search_torah "
        f"and give him the page so he can follow in his own copy. He can send "
        f"you the page itself with /page {page}.",
        f"siddur page: {prayer} → {page}",
    )


_HANDLERS: dict[str, Callable[[dict[str, Any], Any], ToolResult]] = {
    "search_torah": _search_torah,
    "read_text": _read_text,
    "siddur_page": _siddur_page,
}


def run(name: str, arguments: str | dict[str, Any], *, texts=None) -> ToolResult:
    """Execute one tool call. Never raises — the model gets told what went wrong.

    A tool that raises would abort the turn; a tool that reports its failure as
    text lets the model recover, which is usually to search differently.
    """
    texts = texts or default_sefaria

    if isinstance(arguments, str):
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return ToolResult(
                f"Could not parse arguments: {arguments[:200]}", f"{name}: bad arguments"
            )
    else:
        args = arguments or {}

    handler = _HANDLERS.get(name)
    if handler is None:
        return ToolResult(f"No such tool: {name}", f"unknown tool: {name}")

    try:
        return handler(args, texts)
    except Exception as exc:  # a tool must not be able to kill the turn
        return ToolResult(f"{name} failed: {exc}", f"{name}: failed")
