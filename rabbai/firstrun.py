"""`rabbi setup` — the first five minutes.

Everything RabbAI knows about the person it is teaching comes from four
Markdown files in `~/.rabbai/profile`. This asks for enough to write them,
and stores the API key alongside.

Three principles, because this runs once and first impressions are the whole
of it:

**Nothing is required.** Every question can be skipped with Enter. A profile
with only a first name in it works — the teacher will ask about the rest as it
goes, which is a better conversation than a form anyway.

**Nothing is inferred.** Not gender from a name, not tradition from a
community, not observance from either. Pronouns are asked for, and the answer
goes into the prompt verbatim; unanswered means they/them.

**Nothing is overwritten.** A profile that exists is left alone unless
`--force` is passed, so running setup again to change the key cannot cost
someone the file they hand-edited afterwards.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from . import art
from .config import PACKAGE, config, home

TEMPLATES = PACKAGE / "templates"

DIM = "\033[2m"
RESET = "\033[0m"
TEKHELET = "\033[38;5;31m"
AMBER = "\033[38;5;137m"


def _colour(text: str, code: str) -> str:
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return text
    return f"{code}{text}{RESET}"


def say(text: str = "") -> None:
    print(f"  {text}" if text else "")


def ask(question: str, *, note: str = "", default: str = "") -> str:
    """One question. Enter accepts the default, which is usually nothing."""
    say(_colour(question, TEKHELET))
    if note:
        say(_colour(note, DIM))
    try:
        answer = input(f"  {_colour('›', TEKHELET)} ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise
    print()
    return answer or default


def ask_choice(question: str, options: list[tuple[str, str]], *, note: str = "") -> str:
    """A numbered list. Returns the chosen value, or "" if skipped."""
    say(_colour(question, TEKHELET))
    if note:
        say(_colour(note, DIM))
    for i, (label, _) in enumerate(options, start=1):
        say(f"  {_colour(str(i), AMBER)}  {label}")
    say(_colour("  Enter to skip, or type your own answer", DIM))
    try:
        raw = input(f"  {_colour('›', TEKHELET)} ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise
    print()
    if not raw:
        return ""
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1][1]
    return raw  # they typed something better than the options offered


def ask_list(question: str, *, note: str = "", limit: int = 5) -> list[str]:
    """Several answers to one question, one per line, blank to stop.

    Asked as a loop rather than a single comma-separated line because these
    are sentences, and a sentence with a comma in it would split wrongly.
    """
    say(_colour(question, TEKHELET))
    if note:
        say(_colour(note, DIM))
    say(_colour("One per line. Press Enter on an empty line when you are done.",
                DIM))
    answers: list[str] = []
    while len(answers) < limit:
        try:
            raw = input(f"  {_colour('›', TEKHELET)} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise
        if not raw:
            break
        answers.append(raw)
    print()
    return answers


# ---------------------------------------------------------------------------
# the questions
# ---------------------------------------------------------------------------

TRADITIONS = [
    ("Sephardic / Mizrachi", "Sephardic"),
    ("Ashkenazi", "Ashkenazi"),
    ("Chabad / Chassidic", "Chabad"),
    ("Still working that out", "still deciding"),
]

HEBREW_LEVELS = [
    ("I do not read Hebrew yet",
     "I do not read Hebrew. Transliterate everything, always, and translate "
     "before you explain."),
    ("Slowly, with vowels",
     "I read slowly, and only with nikkud. Never assume I can decode an "
     "unpointed word at speed. Transliterate, then translate, then explain — "
     "in that order, inline, without being asked."),
    ("Comfortably, but I miss nuance",
     "I read comfortably but I miss grammatical nuance. Skip the "
     "transliteration; do explain roots and binyanim where they carry the "
     "meaning."),
    ("Fluently",
     "I read fluently. No transliteration needed. Quote the Hebrew and discuss "
     "it directly."),
]

DEPTH = [
    ("One verse, done properly",
     "One verse or one paragraph, worked all the way down, is a complete "
     "session. Cover less ground properly rather than more ground quickly."),
    ("A whole aliyah or chapter at a time",
     "Work a whole aliyah or chapter in a session, verse by verse, and keep "
     "moving — depth on the two or three verses that carry the argument."),
    ("Whatever the text needs",
     "Set the pace by the text rather than by a target. Say when something "
     "deserves an hour and when a paragraph is just narrative."),
]


def run_questions() -> dict[str, Any]:
    say()
    say(_colour("Who is being taught?", AMBER))
    say(_colour("Nothing here is required — press Enter to skip any question.", DIM))
    say(_colour("It all lands in plain Markdown you can edit afterwards.", DIM))
    say()

    name = ask(
        "What should the teacher call you?",
        note="A first name is plenty.",
    )
    pronouns = ask(
        "Your pronouns?",
        note="he / she / they, or however you would put it. "
             "Skip and it will use they.",
    )
    background = ask(
        "Anything it should know about you?",
        note="Where you are from, your family's tradition, what you do, what "
             "brought you to this. One or two sentences, or a paragraph — this "
             "is the part that makes the teaching yours.",
    )
    tradition = ask_choice(
        "Which tradition are you learning inside?",
        TRADITIONS,
        note="If more than one is true — say Sephardic family, Chabad shul — "
             "type both. Holding two at once is what this thing is best at.",
    )
    hebrew = ask_choice(
        "How is your Hebrew reading?",
        HEBREW_LEVELS,
        note="This changes every answer you will get. Be honest; it is the "
             "single most useful thing you can tell it.",
    )
    goal = ask(
        "What do you actually want out of this?",
        note="A real answer helps: 'be able to follow Shabbat davening', "
             "'learn enough to teach my kids', 'understand what I say every "
             "morning'.",
    )
    depth = ask_choice(
        "How much ground should a session cover?",
        DEPTH,
    )
    questions = ask_list(
        "What are the questions you are actually in this for?",
        note="Two or three is plenty, and they should be big: 'what is God', "
             "'why keep mitzvot I do not understand', 'what happens after "
             "death'. Learning mode ties each text back to these, so vague "
             "ones buy you nothing — no verse either answers or fails to "
             "answer 'learn more about Judaism'.",
    )
    return {
        "name": name, "pronouns": pronouns, "background": background,
        "tradition": tradition, "hebrew": hebrew, "goal": goal, "depth": depth,
        "questions": questions,
    }


# ---------------------------------------------------------------------------
# writing the profile
# ---------------------------------------------------------------------------


def _template(name: str) -> str:
    return (TEMPLATES / name).read_text(encoding="utf-8")


def _strip_comments(text: str) -> str:
    """Drop the HTML comments that explain the templates to a human.

    They are instructions for whoever edits the file, not for the model, and
    the model will happily treat "replace these with yours" as a fact about
    the student.
    """
    out, keep = [], True
    for line in text.splitlines():
        if line.lstrip().startswith("<!--"):
            keep = False
        if keep:
            out.append(line)
        if "-->" in line:
            keep = True
    body = "\n".join(out).strip()
    # The removed comment leaves a gap behind it; close it up.
    while "\n\n\n" in body:
        body = body.replace("\n\n\n", "\n\n")
    return body + "\n"


def render_student(answers: dict[str, Any]) -> str:
    name = answers.get("name") or "The student has not given a name yet"
    pronouns = answers.get("pronouns", "").strip()
    pronouns_line = (
        f"Pronouns: {pronouns}." if pronouns
        else "Pronouns not stated — use they/them, and do not guess from a name."
    )

    background = answers.get("background", "").strip()
    tradition = answers.get("tradition", "").strip()
    if tradition:
        strand = (
            f"Learning inside: {tradition}. Where the traditions I hold read a "
            f"text differently, give me each reading and say what is at stake "
            f"in the disagreement — do not resolve it for me."
        )
        background = f"{background}\n\n{strand}" if background else strand
    if not background:
        background = (
            "Nothing recorded yet. Ask about background, tradition and practice "
            "as it becomes relevant rather than assuming any of it."
        )

    hebrew = answers.get("hebrew") or (
        "Unknown — ask, or transliterate and translate by default until told "
        "otherwise."
    )
    goal = answers.get("goal", "").strip()
    style_bits = []
    if goal:
        style_bits.append(f"**What I want from this:** {goal}")
    if answers.get("depth"):
        style_bits.append(answers["depth"])
    style_bits.append(
        "Give me the argument rather than the conclusion. "
        "\"The Rambam holds X because Y\" lands; \"the tradition teaches\" does not."
    )
    learning_style = "\n- ".join(style_bits)

    return _strip_comments(_template("student.md")).format(
        name=name,
        pronouns_line=pronouns_line,
        background=background,
        hebrew=hebrew,
        learning_style=learning_style,
    )


def render_curriculum(answers: dict[str, Any]) -> str:
    goal = answers.get("goal", "").strip()
    extra = (
        f"Whatever serves this: {goal}" if goal
        else "Add anything else you have open — a mussar work, a masechta, "
             "Pirkei Avot between Pesach and Shavuot."
    )
    cadence = answers.get("depth") or (
        "Set the pace by the text rather than by a target."
    )
    return _strip_comments(_template("curriculum.md")).format(
        extra=extra, cadence=cadence
    )


def render_questions(answers: dict[str, Any]) -> str:
    """The anchor questions, or an honest admission that there are none yet.

    Never falls back to the examples in the template. Learning mode ties every
    text it works to one of these, so a shipped example question does not read
    as a placeholder — it reads as a fact about the student, and the teaching
    bends around a question nobody asked.
    """
    asked = [q.strip() for q in answers.get("questions") or [] if q.strip()]
    if asked:
        body = "\n\n".join(
            f"{i}. **{q.rstrip('.')}**" for i, q in enumerate(asked, start=1)
        )
    else:
        body = (
            "None stated yet.\n\n"
            "Do not invent any. Where a text opens onto a question this person "
            "seems to be carrying, name it and ask whether it belongs here — "
            "then it can be written down. Until this file has something in it, "
            "teach the text on its own terms rather than reaching for a "
            "connection."
        )
    return _strip_comments(_template("questions.md")).format(questions=body)


def write_profile(answers: dict[str, Any], *, force: bool = False) -> list[Path]:
    """Write the four profile files. Returns the paths actually written."""
    target = config.profile_dir
    target.mkdir(parents=True, exist_ok=True)

    files = {
        "student.md": render_student(answers),
        "curriculum.md": render_curriculum(answers),
        "questions.md": render_questions(answers),
        "siddur.md": _strip_comments(_template("siddur.md")),
    }

    written = []
    for name, body in files.items():
        path = target / name
        if path.exists() and not force:
            continue
        path.write_text(body, encoding="utf-8")
        written.append(path)
    return written


# ---------------------------------------------------------------------------
# the key
# ---------------------------------------------------------------------------

ENV_TEMPLATE = """\
# RabbAI settings. Written by `rabbi setup`; edit freely.
# Real environment variables always win over this file.

NEURALWATT_API_KEY={key}

# Which models to use. See the README for the current catalog.
RABBAI_MODEL_DEEP=kimi-k3
RABBAI_MODEL_OPS=kimi-k3-fast
RABBAI_VISION_MODEL=kimi-k3-fast

# Where you are, for candle lighting and havdalah.
# Look your city up at https://www.geonames.org — 5128581 is New York.
RABBAI_GEONAMEID={geonameid}
RABBAI_TZ={timezone}

# Thinking on screen: line | off | full
RABBAI_THINKING=line
"""

CITIES = [
    ("New York", "5128581", "America/New_York"),
    ("Los Angeles", "5368361", "America/Los_Angeles"),
    ("Chicago", "4887398", "America/Chicago"),
    ("Miami", "4164138", "America/New_York"),
    ("London", "2643743", "Europe/London"),
    ("Paris", "2988507", "Europe/Paris"),
    ("Jerusalem", "281184", "Asia/Jerusalem"),
    ("Tel Aviv", "293397", "Asia/Tel_Aviv"),
    ("Buenos Aires", "3435910", "America/Argentina/Buenos_Aires"),
    ("Melbourne", "2158177", "Australia/Melbourne"),
]


def ask_key() -> str:
    say(_colour("The model provider", AMBER))
    say(_colour(
        "RabbAI talks to NeuralWatt, an energy-priced API. You need a key.",
        DIM))
    say(_colour("Get one at https://portal.neuralwatt.com — or paste one you "
                "were given.", DIM))
    say()
    if os.environ.get("NEURALWATT_API_KEY"):
        say(_colour("A key is already set in your environment. Leaving it "
                    "alone.", DIM))
        say()
        return ""
    return ask("Paste your API key", note="It is stored only on this machine, "
                                          "in ~/.rabbai/.env")


def ask_city() -> tuple[str, str]:
    choice = ask_choice(
        "Where are you? (for candle lighting and Shabbat times)",
        [(name, name) for name, _, _ in CITIES],
        note="Skip and it will assume New York; /shabbat will still work, with "
             "the wrong times.",
    )
    for name, geonameid, tz in CITIES:
        if choice.lower() == name.lower():
            return geonameid, tz
    return "5128581", "America/New_York"


def write_env(key: str, geonameid: str, timezone: str, *, force: bool = False) -> Path | None:
    path = home() / ".env"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not force:
        # Someone re-running setup to fix their profile must not silently lose
        # a key they pasted the first time.
        if key:
            body = path.read_text(encoding="utf-8")
            if "NEURALWATT_API_KEY" in body:
                body = "\n".join(
                    f"NEURALWATT_API_KEY={key}"
                    if line.startswith("NEURALWATT_API_KEY") else line
                    for line in body.splitlines()
                ) + "\n"
            else:
                body += f"\nNEURALWATT_API_KEY={key}\n"
            path.write_text(body, encoding="utf-8")
            return path
        return None
    path.write_text(
        ENV_TEMPLATE.format(key=key, geonameid=geonameid, timezone=timezone),
        encoding="utf-8",
    )
    # It holds a credential. Nobody else on the machine needs to read it.
    path.chmod(0o600)
    return path


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def needs_setup() -> bool:
    """Whether this installation has ever been set up."""
    return not (config.profile_dir / "student.md").exists()


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rabbi setup",
        description="Set up RabbAI: your key, and who it is teaching.",
    )
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing profile and .env")
    args = parser.parse_args(argv)

    print(art.banner())
    say()
    say(_colour("Setup takes about two minutes and asks nothing you cannot "
                "change later.", DIM))
    say(_colour(f"Everything is written to {home()}", DIM))

    try:
        key = ask_key()
        geonameid, timezone = ask_city()
        answers = run_questions()
    except (EOFError, KeyboardInterrupt):
        say(_colour("Setup abandoned. Nothing was written.", DIM))
        return 1

    env = write_env(key, geonameid, timezone, force=args.force)
    written = write_profile(answers, force=args.force)

    say(_colour("Done.", AMBER))
    if env:
        say(_colour(f"  {env}", DIM))
    for path in written:
        say(_colour(f"  {path}", DIM))
    if not written:
        say(_colour("  profile left as it was — pass --force to rewrite it", DIM))
    say()
    say("Edit any of those files whenever you like; they are read fresh every")
    say("time you ask a question. student.md is the one that shapes every")
    say("answer; questions.md is the one that decides what a text gets tied to.")
    say()
    say(f"Start studying:  {_colour('rabbi', TEKHELET)}")
    say(f"Check it works:  {_colour('rabbi --check', TEKHELET)}")
    say()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(run())
