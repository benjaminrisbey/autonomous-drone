"""What there is to say more of each of the machine's numbers."""

import time
from dataclasses import replace
from typing import Any

import pytest

from air65.dashboard import gauges
from air65.dashboard.machine import Card, Seen, Training
from air65.dashboard.past import Went
from air65.dashboard.words import DAY, HOUR, MINUTE

NOW = time.mktime((2026, 12, 24, 14, 0, 0, 0, 0, -1))
CARD = Card(
    "NVIDIA GeForce RTX 4090",
    busy=0.97,
    used_mb=12288,
    total_mb=24576,
    heat_c=67.6,
    watts=283.7,
    most_watts=450.0,
    fans=0.55,
    to_spare_c=16.0,
    mhz=2730.0,
    most_mhz=3105.0,
    held_by="",
)
SEEN = Seen(
    at=NOW,
    card=CARD,
    processor=0.25,
    threads=48,
    memory_gb=(20.0, 48.0),
    swap_gb=(1.5, 16.0),
    disk_gb=(798.4, 1023.0),
    trainings=[Training(4242, NOW - HOUR, None, None)],
    own=0.012,
)


def hour(*numbers: float | None, highest: float, ago_s: float, known_s: float) -> Went:
    """How a number went: its last minutes, and how high it was how long ago."""
    since = NOW - (len(numbers) - 1) * MINUTE
    return Went(list(numbers), since, highest, NOW - ago_s, NOW - known_s)


def more(seen: Seen, *trains: str) -> dict[str, dict[str, Any]]:
    """What is told of each number, by its name."""
    return {chip["name"]: chip["more"] for chip in gauges.told(seen, trains)}


def rows(told: dict[str, Any]) -> dict[str, str]:
    return {row["name"]: row["value"] for row in told["rows"]}


def test_every_number_has_its_details():
    told = more(SEEN, "own0", "own1")
    assert rows(told["Card"]) == {
        "Graphics card": "NVIDIA GeForce RTX 4090",
        "Training on it": "own0 and own1",
        "Draws": "284 of at most 450 W",
        "Clock speed": "2,730 of at most 3,105 MHz",
        "Held back": "no",
    }
    assert rows(told["Card memory"]) == {"In use": "12.0 of 24.0 GB", "Free": "12.0 GB"}
    assert rows(told["Card heat"]) == {
        "To spare": "16 °C until it slows itself down",
        "Fans": "55 % of their full speed",
    }
    assert rows(told["Processor"]) == {
        "Busy": "about 12 of its 48 threads",
        "This page costs": "1.2 % of one thread",
    }
    assert rows(told["Memory"]) == {
        "In use": "20.0 of 48.0 GB",
        "Free": "28.0 GB",
        "Moved to the disk": "1.5 of at most 16.0 GB",
    }
    assert rows(told["Disk"]) == {"Free": "798 of 1,023 GB"}
    assert all(
        said["means"] and said["why"] == "" and said["hour"] is None for said in told.values()
    )


def test_what_the_card_does_not_say_is_left_out():
    silent = Card("GeForce GTX 1070", 0.5, 4096, 8192, 61, None)
    told = more(replace(SEEN, card=silent, swap_gb=(0.0, 0.0), own=None))
    assert rows(told["Card"]) == {"Graphics card": "GeForce GTX 1070", "Training on it": "nothing"}
    assert rows(told["Card heat"]) == {}
    assert told["Card heat"]["means"].startswith("It is made to run warm")
    assert "Moved to the disk" not in rows(told["Memory"])
    assert "This page costs" not in rows(told["Processor"])
    # And a machine without a card says that, in the one box that there is of it.
    told = more(replace(SEEN, card=None))
    assert set(told) == {"Card", "Processor", "Memory", "Disk"}
    assert (told["Card"]["rows"], told["Card"]["means"]) == ([], gauges.NO_CARD)


@pytest.mark.parametrize(
    ("held_by", "says"),
    [("", "no"), ("heat", "yes, it is too warm"), ("power", "yes, it draws all it may")],
)
def test_it_says_what_holds_the_card_back(held_by, says):
    told = more(replace(SEEN, card=replace(CARD, held_by=held_by, to_spare_c=0.0)))
    assert rows(told["Card"])["Held back"] == says
    assert rows(told["Card heat"])["To spare"] == "none: it slows itself down"


def test_many_trainings_are_counted_once_a_few_are_named():
    names = [f"run{i}" for i in range(50)]
    assert rows(more(SEEN, *names[:4])["Card"])["Training on it"] == "run0, run1, run2 and run3"
    said = rows(more(SEEN, *names)["Card"])["Training on it"]
    assert said == "run0, run1, run2, run3 and 46 more"


def test_how_a_number_went_is_told_with_its_scale():
    heat = hour(20.0, 55.0, None, 90.0, 95.0, highest=95.0, ago_s=0, known_s=4 * MINUTE)
    busy = hour(0.9, 1.0, highest=1.0, ago_s=60, known_s=60)
    told = more(replace(SEEN, went={"Card heat": heat, "Card": busy}))
    assert told["Card heat"]["hour"] == {
        "shares": [0.0, 0.5, None, 1.0, 1.0],  # hotter than the curve reaches is its top
        "low": "20 °C",
        "high": "90 °C",
        "since": "13:56",
    }
    assert rows(told["Card heat"])["Highest since 13:56"] == "95 °C, today 14:00"
    assert told["Card"]["hour"] == {
        "shares": [0.9, 1.0],
        "low": "0 %",
        "high": "100 %",
        "since": "13:59",
    }
    assert rows(told["Card"])["Since 13:59"] == "95 % busy on average"
    # The memory's scale is all there is of it. One minute alone is no curve yet.
    full = hour(6.0, 12.0, highest=18.0, ago_s=0, known_s=60)
    once = hour(12.0, highest=12.0, ago_s=0, known_s=0)
    told = more(replace(SEEN, went={"Card memory": full, "Memory": once}))
    assert told["Card memory"]["hour"] | {"since": ""} == {
        "shares": [0.25, 0.5],
        "low": "0 GB",
        "high": "24 GB",
        "since": "",
    }
    assert told["Memory"]["hour"] is None


def test_after_an_hour_and_after_a_day_it_no_longer_says_since_when():
    busy = hour(*[0.5] * 60, highest=1.0, ago_s=HOUR, known_s=2 * HOUR)
    assert rows(more(replace(SEEN, went={"Card": busy}))["Card"])["Through the last hour"]
    heat = hour(*[70.0] * 60, highest=79.0, ago_s=DAY - HOUR, known_s=DAY - MINUTE)
    said = rows(more(replace(SEEN, went={"Card heat": heat}))["Card heat"])
    assert said["Highest in a day"] == "79 °C, yesterday 15:00"


@pytest.mark.parametrize(
    ("name", "look", "seen"),
    [
        ("Card", "y", replace(SEEN, card=replace(CARD, busy=0.3))),
        ("Card memory", "y", replace(SEEN, card=replace(CARD, used_mb=22000))),
        ("Card memory", "r", replace(SEEN, card=replace(CARD, used_mb=24000))),
        ("Card heat", "y", replace(SEEN, card=replace(CARD, heat_c=82))),
        ("Card heat", "y", replace(SEEN, card=replace(CARD, held_by="heat"))),
        ("Card heat", "r", replace(SEEN, card=replace(CARD, heat_c=88))),
        ("Processor", "y", replace(SEEN, processor=0.95)),
        ("Memory", "y", replace(SEEN, memory_gb=(44.0, 48.0))),
        ("Memory", "r", replace(SEEN, memory_gb=(47.0, 48.0))),
        ("Disk", "y", replace(SEEN, disk_gb=(20.0, 1000.0))),
        ("Disk", "r", replace(SEEN, disk_gb=(3.0, 1000.0))),
    ],
)
def test_a_box_that_is_yellow_or_red_says_why(name, look, seen):
    told = {chip["name"]: chip for chip in gauges.told(seen, ["own0"])}
    assert told[name]["look"] == look
    assert told[name]["more"]["why"] == gauges.WHY[name, look]
    assert [other for other, chip in told.items() if chip["more"]["why"]] == [name]
