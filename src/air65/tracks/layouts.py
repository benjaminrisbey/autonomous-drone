"""What circuits.json says of the circuits, of which circuit.py makes tracks. Nothing here needs
torch, so that the site on the internet can tell their names and records on a small server."""

import json
from functools import cache
from pathlib import Path
from typing import Any

type Layout = dict[str, Any]  # one circuit, as circuits.json has it

LAYOUTS = Path(__file__).with_name("circuits.json")
OWN = "own"  # the maker of the circuits to start with, which nobody races on
# What a training is on unless it is told otherwise. A new circuit doesn't change that by itself.
PRACTISED = ("track1", "track2", "track3", "track4", "track5")


@cache
def layouts() -> dict[str, Layout]:
    """Every circuit by its name, as circuits.json has it."""
    return json.loads(LAYOUTS.read_text(encoding="utf-8"))


def names() -> list[str]:
    return list(layouts())


def races() -> list[str]:
    """The names of the real race tracks, without the ones to start with."""
    return [name for name, layout in layouts().items() if layout["maker"] != OWN]


def about(name: str) -> dict[str, Any]:
    """Its title, who made it, the season it was raced in and its number there, how many gates a
    lap has, and its records: the best human's time for three laps in a row, s, by who flew it. Our
    own have no season or number, and nobody has a time yet on some of the others."""
    layout = layouts()[name]
    return {
        "title": layout["title"],
        "maker": layout["maker"],
        "season": layout.get("season"),
        "number": layout.get("number"),
        "gates": len(layout["gates"]),
        "records": layout["records"],
    }


def drawn() -> dict[str, Layout]:
    """What a drawing of each circuit needs, by its title: the pipes and the guide, as the layout
    has them, in pipe lengths with z up."""
    return {
        layout["title"]: {"pipes": layout["pipes"], "guide": layout["guide"]}
        for layout in layouts().values()
    }
