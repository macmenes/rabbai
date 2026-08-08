"""A line of Torah for the launch screen.

Curated rather than fetched: a quote has to be short enough to sit in two
lines of a terminal and good enough to be worth reading again, and no API
sorts for either. Thirty-odd of them means the same one comes back about
once a month.

`daily()` is stable for a calendar day, so relaunching does not reshuffle it,
and it walks the list rather than hashing into it, so consecutive days never
repeat.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Quote:
    english: str
    source: str
    hebrew: str = ""


QUOTES: tuple[Quote, ...] = (
    Quote(
        "If I am not for myself, who will be for me? And if I am only for "
        "myself, what am I? And if not now, when?",
        "Hillel · Pirkei Avot 1:14",
        "אִם אֵין אֲנִי לִי, מִי לִי. וּכְשֶׁאֲנִי לְעַצְמִי, מָה אֲנִי. וְאִם לֹא עַכְשָׁיו, אֵימָתָי",
    ),
    Quote(
        "Who is wise? One who learns from every person.",
        "Ben Zoma · Pirkei Avot 4:1",
        "אֵיזֶהוּ חָכָם, הַלּוֹמֵד מִכָּל אָדָם",
    ),
    Quote(
        "Who is rich? One who is happy with his portion.",
        "Ben Zoma · Pirkei Avot 4:1",
        "אֵיזֶהוּ עָשִׁיר, הַשָּׂמֵחַ בְּחֶלְקוֹ",
    ),
    Quote(
        "Who is strong? One who masters his own impulse.",
        "Ben Zoma · Pirkei Avot 4:1",
        "אֵיזֶהוּ גִבּוֹר, הַכּוֹבֵשׁ אֶת יִצְרוֹ",
    ),
    Quote(
        "It is not upon you to finish the work, but neither are you free to "
        "abandon it.",
        "Rabbi Tarfon · Pirkei Avot 2:16",
        "לֹא עָלֶיךָ הַמְּלָאכָה לִגְמֹר, וְלֹא אַתָּה בֶן חוֹרִין לִבָּטֵל מִמֶּנָּה",
    ),
    Quote(
        "Make for yourself a teacher, acquire for yourself a friend.",
        "Yehoshua ben Perachyah · Pirkei Avot 1:6",
        "עֲשֵׂה לְךָ רַב, וּקְנֵה לְךָ חָבֵר",
    ),
    Quote(
        "What is hateful to you, do not do to your fellow. That is the whole "
        "Torah — the rest is commentary. Go and learn it.",
        "Hillel · Shabbat 31a",
        "דַּעֲלָךְ סְנֵי לְחַבְרָךְ לָא תַּעֲבֵיד",
    ),
    Quote(
        "Whoever saves a single life, it is as though he saved an entire world.",
        "Mishnah Sanhedrin 4:5",
        "כָּל הַמְקַיֵּים נֶפֶשׁ אַחַת, מַעֲלֶה עָלָיו הַכָּתוּב כְּאִלּוּ קִיֵּים עוֹלָם מָלֵא",
    ),
    Quote(
        "In a place where there are no men, strive to be a man.",
        "Hillel · Pirkei Avot 2:5",
        "וּבְמָקוֹם שֶׁאֵין אֲנָשִׁים, הִשְׁתַּדֵּל לִהְיוֹת אִישׁ",
    ),
    Quote(
        "Do not judge your fellow until you have stood in his place.",
        "Hillel · Pirkei Avot 2:4",
        "אַל תָּדִין אֶת חֲבֵרְךָ עַד שֶׁתַּגִּיעַ לִמְקוֹמוֹ",
    ),
    Quote(
        "Turn it and turn it, for everything is in it.",
        "Ben Bag Bag · Pirkei Avot 5:22",
        "הֲפֹךְ בָּהּ וַהֲפֹךְ בָּהּ, דְּכֹלָּא בָהּ",
    ),
    Quote(
        "The whole world is a very narrow bridge — and the main thing is not "
        "to be afraid at all.",
        "Rebbe Nachman of Breslov · Likutei Moharan II:48",
        "כָּל הָעוֹלָם כֻּלּוֹ גֶּשֶׁר צַר מְאֹד, וְהָעִיקָּר לֹא לְפַחֵד כְּלָל",
    ),
    Quote(
        "If you believe it is possible to ruin, believe it is possible to repair.",
        "Rebbe Nachman of Breslov",
        "אִם אַתָּה מַאֲמִין שֶׁיְּכוֹלִים לְקַלְקֵל, תַּאֲמִין שֶׁיְּכוֹלִים לְתַקֵּן",
    ),
    Quote(
        "He has told you, O man, what is good: only to do justice, to love "
        "kindness, and to walk humbly with your God.",
        "Micah 6:8",
        "הִגִּיד לְךָ אָדָם מַה טּוֹב, עֲשׂוֹת מִשְׁפָּט וְאַהֲבַת חֶסֶד וְהַצְנֵעַ לֶכֶת עִם אֱלֹהֶיךָ",
    ),
    Quote(
        "It is a tree of life to those who hold fast to it.",
        "Proverbs 3:18",
        "עֵץ חַיִּים הִיא לַמַּחֲזִיקִים בָּהּ",
    ),
    Quote(
        "I have set before you life and death, blessing and curse — therefore "
        "choose life.",
        "Deuteronomy 30:19",
        "וּבָחַרְתָּ בַּחַיִּים",
    ),
    Quote(
        "Love your fellow as yourself.",
        "Leviticus 19:18",
        "וְאָהַבְתָּ לְרֵעֲךָ כָּמוֹךָ",
    ),
    Quote(
        "Turn from evil and do good; seek peace and pursue it.",
        "Psalms 34:15",
        "סוּר מֵרָע וַעֲשֵׂה טוֹב, בַּקֵּשׁ שָׁלוֹם וְרָדְפֵהוּ",
    ),
    Quote(
        "The beginning of wisdom is the awe of God.",
        "Psalms 111:10",
        "רֵאשִׁית חָכְמָה יִרְאַת יְיָ",
    ),
    Quote(
        "For everything there is a season, and a time for every purpose under "
        "heaven.",
        "Ecclesiastes 3:1",
        "לַכֹּל זְמָן, וְעֵת לְכָל חֵפֶץ תַּחַת הַשָּׁמָיִם",
    ),
    Quote(
        "Much have I learned from my teachers, more from my colleagues, and "
        "from my students most of all.",
        "Rabbi Chanina · Ta'anit 7a",
        "הַרְבֵּה לָמַדְתִּי מֵרַבּוֹתַי, וּמֵחֲבֵרַי יוֹתֵר מֵרַבּוֹתַי, וּמִתַּלְמִידַי יוֹתֵר מִכֻּלָּן",
    ),
    Quote(
        "Say little and do much.",
        "Shammai · Pirkei Avot 1:15",
        "אֱמֹר מְעַט וַעֲשֵׂה הַרְבֵּה",
    ),
    Quote(
        "Be of the disciples of Aaron: loving peace and pursuing peace, loving "
        "people and drawing them near to Torah.",
        "Hillel · Pirkei Avot 1:12",
        "הֱוֵי מִתַּלְמִידָיו שֶׁל אַהֲרֹן, אוֹהֵב שָׁלוֹם וְרוֹדֵף שָׁלוֹם",
    ),
    Quote(
        "Study is greater — for study leads to action.",
        "Kiddushin 40b",
        "תַּלְמוּד גָּדוֹל, שֶׁהַתַּלְמוּד מֵבִיא לִידֵי מַעֲשֶׂה",
    ),
    Quote(
        "Where there is no flour there is no Torah; where there is no Torah "
        "there is no flour.",
        "Rabbi Elazar ben Azaryah · Pirkei Avot 3:17",
        "אִם אֵין קֶמַח, אֵין תּוֹרָה. אִם אֵין תּוֹרָה, אֵין קֶמַח",
    ),
    Quote(
        "Do not look at the jug, but at what is inside it.",
        "Rabbi Meir · Pirkei Avot 4:20",
        "אַל תִּסְתַּכֵּל בַּקַּנְקַן, אֶלָּא בְּמַה שֶּׁיֶּשׁ בּוֹ",
    ),
    Quote(
        "Any love that depends on a thing — when the thing is gone, the love "
        "is gone.",
        "Pirkei Avot 5:16",
        "כָּל אַהֲבָה שֶׁהִיא תְלוּיָה בְדָבָר, בָּטֵל דָּבָר, בְּטֵלָה אַהֲבָה",
    ),
    Quote(
        "Beloved is man, for he was created in the image of God.",
        "Rabbi Akiva · Pirkei Avot 3:14",
        "חָבִיב אָדָם שֶׁנִּבְרָא בְצֶלֶם",
    ),
    Quote(
        "The day is short, the work is great — and the Master of the house is "
        "pressing.",
        "Rabbi Tarfon · Pirkei Avot 2:15",
        "הַיּוֹם קָצָר וְהַמְּלָאכָה מְרֻבָּה",
    ),
    Quote(
        "Even if a sharp sword rests upon a man's neck, let him not despair of "
        "mercy.",
        "Rabbi Yochanan · Berakhot 10a",
        "אֲפִלּוּ חֶרֶב חַדָּה מֻנַּחַת עַל צַוָּארוֹ שֶׁל אָדָם, אַל יִמְנַע עַצְמוֹ מִן הָרַחֲמִים",
    ),
    Quote(
        "Scholars of Torah increase peace in the world.",
        "Rabbi Elazar · Berakhot 64a",
        "תַּלְמִידֵי חֲכָמִים מַרְבִּים שָׁלוֹם בָּעוֹלָם",
    ),
    Quote(
        "Run to a light mitzvah as to a weighty one, and flee from "
        "transgression — for one mitzvah draws another after it.",
        "Ben Azzai · Pirkei Avot 4:2",
        "הֱוֵי רָץ לְמִצְוָה קַלָּה כְּבַחֲמוּרָה, וּבוֹרֵחַ מִן הָעֲבֵרָה",
    ),
    Quote(
        "Free will is granted to every person.",
        "Rambam · Hilchot Teshuvah 5:1",
        "רְשׁוּת לְכָל אָדָם נְתוּנָה",
    ),
    Quote(
        "I found nothing better for the body than silence.",
        "Shimon ben Gamliel · Pirkei Avot 1:17",
        "וְלֹא מָצָאתִי לַגּוּף טוֹב אֶלָּא שְׁתִיקָה",
    ),
)


def daily(on: date | None = None) -> Quote:
    """The quote for a given day — the same one all day, a new one tomorrow.

    Indexing by ordinal walks the list one step per day, so the sequence never
    repeats until it has been all the way round.
    """
    on = on or date.today()
    return QUOTES[on.toordinal() % len(QUOTES)]


def random_quote(exclude: Quote | None = None) -> Quote:
    """A quote at random, never the one already on screen."""
    pool = [q for q in QUOTES if q != exclude] or list(QUOTES)
    return random.choice(pool)
