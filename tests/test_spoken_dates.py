from datetime import date

import pytest

from app.agent.local_prompts import local_instructions
from app.agent.spoken_dates import spoken_date
from app.agent.states import State

FRIDAY = date(2026, 12, 18)


@pytest.mark.parametrize("text, day", [
    ("Day after tomrrw", 20), ("the day after tomorrow", 20), ("I will pay tomorrow.", 19),
    ("today itself", 18), ("on Monday", 21), ("in 5 days", 23), ("On the 22nd", 22),
    ("परसों कर दूँगा", 20), ("कल कर दूँगा।", 19), ("आज ही", 18), ("Monday को pay करूँगा", 21),
    ("बुधवार को", 23), ("पाँच दिन में", 23), ("22 तारीख को", 22), ("parso kar dunga", 20),
    ("kal pakka", 19), ("teen din mein", 21), ("Friday", 25),  # said on a Friday: next week
])
def test_clear_dates(text, day):
    assert spoken_date(text, FRIDAY) == date(2026, 12, day)


@pytest.mark.parametrize("text", [
    "", "I need some time", "not tomorrow, Monday", "आजकल पैसे नहीं हैं", "मेरे 17150 रुपये", "मैं do minute में"])
def test_unclear_dates_are_left_to_the_model(text):
    assert spoken_date(text, FRIDAY) is None


def test_crosses_the_year():
    assert spoken_date("परसों", date(2026, 12, 30)) == date(2027, 1, 1)


def test_hint_is_only_given_in_the_resolve_step():
    for state in State:
        text = local_instructions(state, "hi", FRIDAY, 3500, 500, date(2026, 10, 12), "परसों")
        assert ("just named Sunday 20-12-2026" in text) is (state == State.RESOLVE)
