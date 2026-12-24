"""How the machine's numbers went through the last day."""

import pytest

from air65.dashboard.past import Past, Went
from air65.dashboard.words import DAY, HOUR, MINUTE
from shared import there

START = 1798000020.0  # the beginning of a minute, in seconds since 1970


def went(past: Past, *looks: tuple[float, float]) -> Went:
    """How a number went that was `number` so many seconds after the start, for each of the
    looks at it."""
    found = {}
    for after_s, number in looks:
        found = past.add({"heat": number}, START + after_s)
    return there(found.get("heat"))


def test_each_minute_has_its_average_and_the_highest_is_known_with_its_time():
    said = went(Past(), (0, 60.0), (5, 64.0), (55, 62.0), (60, 70.0), (125, 66.0))
    assert said.hour == [pytest.approx(62.0), 70.0, 66.0]
    assert said.hour_since == said.since == START
    assert (said.highest, said.highest_at) == (70.0, START + 60)


def test_a_minute_that_nothing_is_known_of_is_a_gap():
    # The computer slept for three minutes, or the card did not answer.
    assert went(Past(), (0, 60.0), (240, 50.0)).hour == [60.0, None, None, None, 50.0]


def test_the_curve_is_of_an_hour_and_the_highest_of_a_day():
    past = Past()
    said = went(past, (0, 90.0), *((minute * MINUTE, 50.0) for minute in range(1, 200)))
    assert said.hour == [50.0] * 60
    assert said.hour_since == START + 199 * MINUTE - HOUR + MINUTE
    assert (said.highest, said.highest_at, said.since) == (90.0, START, START)
    # A day after it was that high, that is forgotten.
    assert went(past, (DAY - MINUTE, 51.0)).highest == 90.0
    said = went(past, (DAY, 51.0))
    assert (said.highest, said.highest_at) == (51.0, START + DAY - MINUTE)
    assert said.since == START + MINUTE


def test_a_number_that_is_not_known_at_first_begins_later():
    past = Past()
    past.add({"heat": 60.0}, START)
    said = past.add({"heat": 61.0, "busy": 0.5}, START + 65)
    assert set(said) == {"heat", "busy"}
    assert (said["heat"].since, said["busy"].since) == (START, START + MINUTE)
    assert set(past.add({"heat": 61.0}, START + 70)) == {"heat"}


def test_a_clock_that_is_set_back_stops_nothing():
    assert went(Past(), (0, 60.0), (300, 61.0), (120, 62.0)).highest == 62.0
