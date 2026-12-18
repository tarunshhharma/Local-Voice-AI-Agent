"""Turn common spoken dates (English, Hindi, Roman Hindi) into a real date, without an LLM.

The 3B model often got these wrong, and a wrong promise date is a wrong record. Only clear cases
are handled: no date, or two different ones, returns None and the model decides.
"""
import re
from datetime import date, timedelta

DAYS_AHEAD = {
    "today": 0, "aaj": 0, "आज": 0,
    "tomorrow": 1, "kal": 1, "कल": 1,
    "parso": 2, "parson": 2, "परसों": 2, "परसो": 2,
}
WEEKDAYS = [  # Monday first, like date.weekday()
    {"monday", "somvar", "somwar", "सोमवार"},
    {"tuesday", "mangalvar", "mangalwar", "मंगलवार"},
    {"wednesday", "budhvar", "budhwar", "बुधवार"},
    {"thursday", "guruvar", "guruwar", "गुरुवार"},
    {"friday", "shukravar", "shukrawar", "शुक्रवार"},
    {"saturday", "shanivar", "shaniwar", "शनिवार"},
    {"sunday", "ravivar", "raviwar", "itvaar", "रविवार", "इतवार"},
]
NUMBERS = {
    word: number
    for number, words in enumerate([
        "one ek एक", "two do दो", "three teen तीन", "four chaar char चार",
        "five paanch panch पाँच पांच", "six chhe che छह छः", "seven saat सात",
    ], start=1)
    for word in words.split()
}
DAY_WORDS = {"day", "days", "din", "दिन", "दिनों"}
DATE_WORDS = {"tareekh", "tarikh", "तारीख", "तारीख़"}


def spoken_date(text: str, today: date) -> date | None:
    """The one date the caller clearly named, or None. "कल" can also mean yesterday, so the
    result only applies if the caller is promising to pay; the prompt says so."""
    text = text.lower()
    found = set()
    if "day after" in text:  # also catches a misspelt "tomorrow"
        found.add(today + timedelta(days=2))
        text = re.sub(r"(the )?day after( tomorrow)?", " ", text)

    words = [w for w in re.split(r"[\s,.!?।]+", text) if w]
    for i, word in enumerate(words):
        following = words[i + 1] if i + 1 < len(words) else ""
        if word in DAYS_AHEAD:
            found.add(today + timedelta(days=DAYS_AHEAD[word]))
        for weekday, names in enumerate(WEEKDAYS):
            if word in names:  # the next one; said on a Monday, "Monday" means next week
                found.add(today + timedelta(days=(weekday - today.weekday() - 1) % 7 + 1))
        number = int(word) if word.isdecimal() else NUMBERS.get(word)
        if number and number <= 31 and following in DAY_WORDS:
            found.add(today + timedelta(days=number))
        ordinal = re.fullmatch(r"(\d{1,2})(st|nd|rd|th)", word)
        day_of_month = int(ordinal[1]) if ordinal else number if following in DATE_WORDS else None
        if day_of_month:
            found |= {d for d in (today + timedelta(days=n) for n in range(28)) if d.day == day_of_month}
    return found.pop() if len(found) == 1 else None
