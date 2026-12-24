"""How times and numbers are said on the screens."""

import json
import math
import time

import pytest

from air65.dashboard import words


def at(day: int, hour: int, minute: int, second: int = 0) -> float:
    """A moment of December 2026, here."""
    return time.mktime((2026, 12, day, hour, minute, second, 0, 0, -1))


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (-3, "0 s"),
        (45, "45 s"),
        (120, "2 min"),
        (200, "3 min 20 s"),
        (2520, "42 min"),
        (3599, "1 h"),
        (5340, "1 h 29 min"),
        (7200, "2 h"),
        (86399, "1 day"),
        (183600, "2 days 3 h"),
    ],
)
def test_how_long_something_takes(seconds, said):
    assert words.lasting(seconds) == said


@pytest.mark.parametrize(
    ("seconds", "said"),
    [
        (1, "1 second"),
        (90, "90 seconds"),
        (3000, "50 minutes"),
        (7 * 3600, "7 hours"),
        (174 * 86400, "174 days"),
        (4.2 * 365.25 * 86400, "4.2 years"),
    ],
)
def test_a_long_time_in_the_one_unit_that_suits_it(seconds, said):
    assert words.roughly(seconds) == said


@pytest.mark.parametrize(
    ("count", "said"),
    [(131460, "131,460"), (48e6, "48 million"), (1.5e9, "1.5 billion"), (2.5e12, "2.5 trillion")],
)
def test_a_count_too_long_to_read_as_digits(count, said):
    assert words.big(count) == said


def test_counts_shares_and_lists():
    assert words.many(1, "day") == "1 day"
    assert words.many(1000, "drone") == "1,000 drones"
    assert words.percent(0.364) == "36 %"
    assert [words.listed(things) for things in ([], ["a"], ["a", "b"])] == ["", "a", "a and b"]
    assert words.listed(["Track 1", "Track 2", "Track 3"]) == "Track 1, Track 2 and Track 3"


def test_the_time_of_day():
    assert words.clock(at(23, 22, 14, 5)) == "22:14"
    assert words.clock(at(23, 22, 14, 5), seconds=True) == "22:14:05"


def test_a_day_is_said_in_words_while_it_is_near():
    now = at(23, 22, 30)
    assert words.when(at(23, 22, 14), now) == "today 22:14"
    assert words.when(at(22, 9, 30), now) == "yesterday 09:30"
    assert words.when(at(21, 18, 2), now) == "21 Dec 18:02"
    assert words.when(at(23, 23, 55), at(24, 0, 5)) == "yesterday 23:55"  # ten minutes ago


@pytest.mark.parametrize(
    ("years", "said"),
    [
        (0, "December 2026"),
        (0.1, "November 2026"),
        (24.3, "September 2002"),
        (2025, "December 1"),
        (2026, "1 BC"),
        (5000, "2975 BC"),
    ],
)
def test_the_month_that_something_so_long_began_in(years, said):
    assert words.month_ago(years * words.YEAR, at(24, 12, 0)) == said


def test_what_is_no_number_is_sent_as_nothing():
    told = {"reward": math.nan, "curve": [1.0, math.inf, -math.inf], "pair": (2, "x"), "none": None}
    sent = words.clean(told)
    assert sent == {"reward": None, "curve": [1.0, None, None], "pair": [2, "x"], "none": None}
    assert json.loads(json.dumps(sent, allow_nan=False)) == sent
