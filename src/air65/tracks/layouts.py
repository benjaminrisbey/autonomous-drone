"""What circuits.json says of the circuits, of which circuit.py makes tracks. Nothing here needs
torch, so that the site on the internet can tell their names and records on a small server."""

import json
from functools import cache
from pathlib import Path
from typing import Any

type Layout = dict[str, Any]  # one circuit, as circuits.json has it

LAYOUTS = Path(__file__).with_name("circuits.json")


@cache
def layouts() -> dict[str, Layout]:
    """Every circuit by its name, as circuits.json has it."""
    return json.loads(LAYOUTS.read_text(encoding="utf-8"))


def names() -> list[str]:
    return list(layouts())


def races() -> list[str]:
    """The names of the real race tracks, without the ones to start with."""
    return [name for name, layout in layouts().items() if layout["records"]]


def about(name: str) -> dict[str, Any]:
    """Its title, how many gates a lap has, and its records: the best times known for three laps
    in a row, s, by who flew them."""
    layout = layouts()[name]
    return {
        "title": layout["title"],
        "gates": len(layout["gates"]),
        "records": layout["records"],
    }
