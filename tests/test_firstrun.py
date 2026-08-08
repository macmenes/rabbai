"""The first-run setup.

This is the only code in the project that a person meets before they have any
idea what it does, so the tests are about what it must never do: assume, lose
something, or require an answer.
"""

import pytest

from rabbai import firstrun
from rabbai.config import Config


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RABBAI_HOME", str(tmp_path))
    # `config` is a module-level singleton built at import; point its paths at
    # the temporary home for the duration of the test.
    monkeypatch.setattr(firstrun.config, "profile_dir", tmp_path / "profile")
    return tmp_path


def answers(**overrides):
    base = {"name": "", "pronouns": "", "background": "", "tradition": "",
            "hebrew": "", "goal": "", "depth": "", "questions": []}
    base.update(overrides)
    return base


class TestStudentProfile:
    def test_a_name_and_pronouns_land_verbatim(self):
        out = firstrun.render_student(answers(name="Miriam", pronouns="she/her"))
        assert "Miriam" in out
        assert "Pronouns: she/her" in out

    def test_no_pronouns_means_they_and_says_not_to_guess(self):
        """A name is not evidence of gender, and the model will guess if let."""
        out = firstrun.render_student(answers(name="Ariel"))
        assert "they/them" in out
        assert "do not guess from a name" in out

    def test_unusual_pronouns_are_not_normalised(self):
        out = firstrun.render_student(answers(pronouns="he/they, either is fine"))
        assert "he/they, either is fine" in out

    def test_an_empty_profile_still_produces_a_usable_file(self):
        """Every question is skippable, so all of them being skipped must work."""
        out = firstrun.render_student(answers())
        assert "has not given a name yet" in out
        assert "Ask about background" in out
        assert "they/them" in out

    def test_two_traditions_are_carried_as_a_tension_to_hold(self):
        out = firstrun.render_student(
            answers(tradition="Sephardic family, Chabad shul")
        )
        assert "Sephardic family, Chabad shul" in out
        assert "do not resolve it for me" in out

    def test_the_hebrew_answer_becomes_an_instruction(self):
        out = firstrun.render_student(answers(hebrew=firstrun.HEBREW_LEVELS[0][1]))
        assert "Transliterate everything" in out

    def test_an_unstated_hebrew_level_defaults_to_transliterating(self):
        out = firstrun.render_student(answers())
        assert "transliterate and translate by default" in out

    def test_the_goal_is_quoted_back(self):
        out = firstrun.render_student(answers(goal="follow Shabbat davening"))
        assert "follow Shabbat davening" in out

    def test_the_explanatory_comments_do_not_reach_the_model(self):
        """The templates explain themselves to whoever edits them; a model reads
        'replace these with yours' as a fact about the student."""
        out = firstrun.render_student(answers(name="Yosef"))
        assert "<!--" not in out
        assert "rabbi setup" not in out

    def test_no_stray_braces_survive_the_template(self):
        out = firstrun.render_student(answers(name="Yosef"))
        assert "{" not in out and "}" not in out


class TestAnchorQuestions:
    """The file learning mode reaches for every time it works a text.

    The failure that matters here is silent: a shipped example question does
    not read to the model as a placeholder, it reads as a fact about the
    student, and every session afterwards bends toward a question nobody
    asked.
    """

    def test_stated_questions_are_the_file(self):
        out = firstrun.render_questions(answers(questions=[
            "What is God", "Why keep mitzvot I do not understand",
        ]))
        assert "What is God" in out
        assert "Why keep mitzvot I do not understand" in out

    def test_they_are_numbered_in_the_order_given(self):
        out = firstrun.render_questions(answers(questions=["First", "Second"]))
        assert out.index("First") < out.index("Second")
        assert "1. **First**" in out
        assert "2. **Second**" in out

    def test_the_example_questions_never_reach_a_real_profile(self):
        for given in ([], ["What is God"]):
            out = firstrun.render_questions(answers(questions=given))
            assert "Ta'amei hamitzvot" not in out
            assert "finite person relate to something infinite" not in out

    def test_saying_nothing_admits_it_rather_than_inventing(self):
        out = firstrun.render_questions(answers())
        assert "None stated yet" in out
        assert "Do not invent any" in out

    def test_blank_lines_are_not_counted_as_questions(self):
        out = firstrun.render_questions(answers(questions=["  ", ""]))
        assert "None stated yet" in out

    def test_no_stray_braces_survive_the_template(self):
        """`.format` runs on this file; an unescaped brace would raise."""
        assert "{" not in firstrun.render_questions(answers(questions=["Q"]))


class TestAskList:
    def test_it_collects_until_a_blank_line(self, monkeypatch):
        monkeypatch.setattr("builtins.input", _replies(["one", "two", ""]))
        assert firstrun.ask_list("q") == ["one", "two"]

    def test_answering_nothing_at_all_is_allowed(self, monkeypatch):
        monkeypatch.setattr("builtins.input", _replies([""]))
        assert firstrun.ask_list("q") == []

    def test_it_stops_at_the_limit_without_waiting_for_a_blank(self, monkeypatch):
        monkeypatch.setattr("builtins.input", _replies(["a", "b", "c"]))
        assert firstrun.ask_list("q", limit=2) == ["a", "b"]


def _replies(lines):
    it = iter(lines)

    def fake(_prompt=""):
        return next(it)

    return fake


class TestWritingFiles:
    def test_it_writes_the_four_profile_files(self, fake_home):
        written = firstrun.write_profile(answers(name="Dvora"))
        names = {p.name for p in written}
        assert names == {"student.md", "curriculum.md", "questions.md", "siddur.md"}
        assert (fake_home / "profile" / "student.md").read_text().count("Dvora")

    def test_it_will_not_overwrite_an_edited_profile(self, fake_home):
        firstrun.write_profile(answers(name="Dvora"))
        edited = fake_home / "profile" / "student.md"
        edited.write_text("# my own words", encoding="utf-8")

        again = firstrun.write_profile(answers(name="Someone Else"))

        assert again == []
        assert edited.read_text() == "# my own words"

    def test_force_rewrites(self, fake_home):
        firstrun.write_profile(answers(name="Dvora"))
        (fake_home / "profile" / "student.md").write_text("x", encoding="utf-8")
        firstrun.write_profile(answers(name="Rivka"), force=True)
        assert "Rivka" in (fake_home / "profile" / "student.md").read_text()

    def test_the_curriculum_mentions_the_stated_goal(self, fake_home):
        firstrun.write_profile(answers(goal="teach my grandchildren"))
        assert "teach my grandchildren" in (
            fake_home / "profile" / "curriculum.md"
        ).read_text()


class TestEnvFile:
    def test_it_writes_the_key_and_locks_the_file(self, fake_home):
        path = firstrun.write_env("sk-secret", "2988507", "Europe/Paris")
        assert "NEURALWATT_API_KEY=sk-secret" in path.read_text()
        assert "RABBAI_GEONAMEID=2988507" in path.read_text()
        # It holds a credential; nobody else on the machine needs to read it.
        assert oct(path.stat().st_mode)[-3:] == "600"

    def test_a_second_run_replaces_the_key_without_losing_the_rest(self, fake_home):
        path = firstrun.write_env("sk-first", "5128581", "America/New_York")
        path.write_text(path.read_text() + "\nRABBAI_THINKING=off\n")

        firstrun.write_env("sk-second", "5128581", "America/New_York")

        body = path.read_text()
        assert "sk-second" in body and "sk-first" not in body
        assert "RABBAI_THINKING=off" in body

    def test_a_second_run_with_no_key_changes_nothing(self, fake_home):
        path = firstrun.write_env("sk-first", "5128581", "America/New_York")
        before = path.read_text()
        assert firstrun.write_env("", "5128581", "America/New_York") is None
        assert path.read_text() == before

    def test_a_key_can_be_added_to_a_file_that_lacked_one(self, fake_home):
        path = fake_home / ".env"
        path.write_text("RABBAI_THINKING=full\n", encoding="utf-8")
        firstrun.write_env("sk-late", "5128581", "America/New_York")
        assert "sk-late" in path.read_text()
        assert "RABBAI_THINKING=full" in path.read_text()


class TestCityChoice:
    def test_a_known_city_sets_its_geonames_id_and_zone(self, monkeypatch):
        monkeypatch.setattr(firstrun, "ask_choice", lambda *a, **k: "Jerusalem")
        assert firstrun.ask_city() == ("281184", "Asia/Jerusalem")

    def test_skipping_falls_back_to_new_york(self, monkeypatch):
        monkeypatch.setattr(firstrun, "ask_choice", lambda *a, **k: "")
        assert firstrun.ask_city() == ("5128581", "America/New_York")

    def test_an_unlisted_city_does_not_crash(self, monkeypatch):
        monkeypatch.setattr(firstrun, "ask_choice", lambda *a, **k: "Casablanca")
        geonameid, tz = firstrun.ask_city()
        assert geonameid and tz


class TestNeedsSetup:
    def test_a_fresh_install_needs_it(self, fake_home):
        assert firstrun.needs_setup()

    def test_a_configured_one_does_not(self, fake_home):
        firstrun.write_profile(answers(name="Dvora"))
        assert not firstrun.needs_setup()


class TestChoices:
    def test_a_number_selects(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *a: "2")
        assert firstrun.ask_choice("?", [("a", "A"), ("b", "B")]) == "B"

    def test_out_of_range_is_taken_as_free_text(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *a: "9")
        assert firstrun.ask_choice("?", [("a", "A")]) == "9"

    def test_free_text_beats_the_options_offered(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *a: "Yemenite, actually")
        assert firstrun.ask_choice("?", [("a", "A")]) == "Yemenite, actually"

    def test_enter_skips(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda *a: "")
        assert firstrun.ask_choice("?", [("a", "A")]) == ""


class TestValidate:
    def test_a_missing_profile_is_reported_as_a_problem(self, tmp_path):
        problems = Config(api_key="k", profile_dir=tmp_path / "none").validate()
        assert any("rabbi setup" in p for p in problems)

    def test_a_missing_key_points_at_setup_too(self, tmp_path):
        profile = tmp_path / "profile"
        profile.mkdir()
        (profile / "student.md").write_text("x", encoding="utf-8")
        problems = Config(api_key="", profile_dir=profile).validate()
        assert len(problems) == 1
        assert "rabbi setup" in problems[0]
