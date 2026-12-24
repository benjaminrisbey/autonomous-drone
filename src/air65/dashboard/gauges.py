"""The machine's numbers at the top of every screen, each with what there is to say more of it: its
details, how it went through the last hour, what it means, and why its box is yellow or red.
"""

from collections.abc import Callable, Sequence
from typing import Any

from .machine import HOT_C, Card, Seen, chips
from .past import Went
from .words import DAY, HOUR, MINUTE, clock, listed, percent, when

type Row = tuple[str, str]  # what something is called, and what is said of it

NAMED = 4  # of the trainings that run, before the rest are only counted
HEAT_C = (20.0, 90.0)  # from the bottom of the heat's curve to its top
HELD_BY = {"": "no", "heat": "yes, it is too warm", "power": "yes, it draws all it may"}
NO_CARD = "This machine has no graphics card that nvidia-smi knows of."
MEANS = {
    "Card": "How much of the time the graphics card computes. The drones fly on it and the pilot "
    "learns on it, so busy is good: a training that leaves it idle is waiting for something.",
    "Card memory": "What the trainings hold on the card. Another one needs room here to start.",
    "Card heat": f"It is made to run warm: up to {HOT_C[0]:.0f} °C is usual. When it gets too warm "
    "it slows itself down, which costs time and does no harm.",
    "Processor": "A training needs little of it. It flies the pilots again for replays.",
    "Memory": "The computer's own, not the card's.",
    "Disk": "The room that is left for runs and replays.",
}
WHY = {  # a box is yellow or red
    ("Card", "y"): "A training runs, and yet the card is idle more than half of the time.",
    ("Card memory", "y"): "Little room is left on it. Another training may not fit.",
    ("Card memory", "r"): "It is all but full. A training that asks for more ends with an error.",
    ("Card heat", "y"): "It slows itself down soon, or does so already. See that air gets to it.",
    ("Card heat", "r"): "It is too hot. See that air gets to it.",
    ("Processor", "y"): "Nearly all of it is in use, so a replay takes longer to make.",
    (
        "Memory",
        "y",
    ): "Little of it is left. What finds no room goes to the disk, and is slow there.",
    ("Memory", "r"): "It is all but full. Programs become very slow, or are ended.",
    ("Disk", "y"): "Little room is left for new runs.",
    ("Disk", "r"): "It is all but full. Soon a training can no longer save its pilot.",
}


def _gb(amount: float) -> str:
    return f"{amount:.1f} GB"


def _whole_gb(amount: float) -> str:
    return f"{amount:.0f} GB"


def _degrees(heat: float) -> str:
    return f"{heat:.0f} °C"


def _average(went: Went | None) -> list[Row]:
    """How busy something was on average in the last hour, or since the dashboard began."""
    known = [share for share in went.hour if share is not None] if went else []
    if went is None or len(known) < 2:
        return []
    whole = len(went.hour) * MINUTE >= HOUR
    name = "Through the last hour" if whole else f"Since {clock(went.hour_since)}"
    return [(name, f"{percent(sum(known) / len(known))} busy on average")]


def _highest(went: Went | None, now: float, said: Callable[[float], str]) -> list[Row]:
    """How high a number was in the last day, or since the dashboard began."""
    if went is None:
        return []
    whole = now - went.since > DAY - 2 * MINUTE
    name = "Highest in a day" if whole else f"Highest since {clock(went.since)}"
    return [(name, f"{said(went.highest)}, {when(went.highest_at, now)}")]


def _hour(
    went: Went | None, low: float, high: float, said: Callable[[float], str]
) -> dict[str, Any] | None:
    """The curve of the last hour, as shares of the way from `low` to `high`, or None where there
    is no more than a minute of it yet."""
    if went is None or len(went.hour) < 2 or high <= low:
        return None
    shares = [
        None if number is None else round(min(max((number - low) / (high - low), 0.0), 1.0), 3)
        for number in went.hour
    ]
    since = clock(went.hour_since)
    return {"shares": shares, "low": said(low), "high": said(high), "since": since}


def _card(card: Card, seen: Seen, trains: Sequence[str]) -> dict[str, list[Row]]:
    """The details of the card's three numbers."""
    more = [f"{len(trains) - NAMED} more"] if len(trains) > NAMED else []
    names = listed([*trains[:NAMED], *more]) or "nothing"
    busy = [("Graphics card", card.name), ("Training on it", names)]
    busy += _average(seen.went.get("Card"))
    if card.watts is not None:
        most = f" of at most {card.most_watts:.0f}" if card.most_watts is not None else ""
        busy.append(("Draws", f"{card.watts:.0f}{most} W"))
    if card.mhz is not None:
        most = f" of at most {card.most_mhz:,.0f}" if card.most_mhz is not None else ""
        busy.append(("Clock speed", f"{card.mhz:,.0f}{most} MHz"))
    if card.held_by is not None:
        busy.append(("Held back", HELD_BY[card.held_by]))

    used, total = card.used_mb / 1024, card.total_mb / 1024
    full = [("In use", f"{used:.1f} of {_gb(total)}"), ("Free", _gb(total - used))]
    full += _highest(seen.went.get("Card memory"), seen.at, _gb)

    heat = []
    if card.to_spare_c is not None:
        spare = f"{_degrees(card.to_spare_c)} until it slows itself down"
        heat.append(("To spare", spare if card.to_spare_c > 0 else "none: it slows itself down"))
    if card.fans is not None:
        heat.append(("Fans", f"{percent(card.fans)} of their full speed"))
    heat += _highest(seen.went.get("Card heat"), seen.at, _degrees)
    return {"Card": busy, "Card memory": full, "Card heat": heat}


def _rows(seen: Seen, trains: Sequence[str]) -> dict[str, list[Row]]:
    """The details of every number, by the name of its box."""
    rows = _card(seen.card, seen, trains) if seen.card else {"Card": []}
    if seen.processor is not None:
        threads = f"about {seen.processor * seen.threads:.0f} of its {seen.threads} threads"
        rows["Processor"] = [("Busy", threads)]
        rows["Processor"] += _highest(seen.went.get("Processor"), seen.at, percent)
        if seen.own is not None:
            rows["Processor"].append(("This page costs", f"{100 * seen.own:.1f} % of one thread"))
    (used, total), (swapped, swap) = seen.memory_gb, seen.swap_gb
    rows["Memory"] = [("In use", f"{used:.1f} of {_gb(total)}"), ("Free", _gb(total - used))]
    if swap:
        rows["Memory"].append(("Moved to the disk", f"{swapped:.1f} of at most {_gb(swap)}"))
    rows["Memory"] += _highest(seen.went.get("Memory"), seen.at, _gb)
    free, disk = seen.disk_gb
    rows["Disk"] = [("Free", f"{free:,.0f} of {disk:,.0f} GB")]
    return rows


def told(seen: Seen, trains: Sequence[str]) -> list[dict[str, Any]]:
    """The machine's numbers for the top of the screen, each as chips() has it and with all there
    is to say more of it. `trains` are the names of the trainings that run."""
    rows, card_gb = _rows(seen, trains), seen.card.total_mb / 1024 if seen.card else 0.0
    curves = {
        "Card": _hour(seen.went.get("Card"), 0.0, 1.0, percent),
        "Card memory": _hour(seen.went.get("Card memory"), 0.0, card_gb, _whole_gb),
        "Card heat": _hour(seen.went.get("Card heat"), *HEAT_C, _degrees),
        "Processor": _hour(seen.went.get("Processor"), 0.0, 1.0, percent),
        "Memory": _hour(seen.went.get("Memory"), 0.0, seen.memory_gb[1], _whole_gb),
    }
    found = []
    for chip in chips(seen):
        name = chip["name"]
        more = {
            "rows": [{"name": says, "value": value} for says, value in rows[name]],
            "hour": curves.get(name),
            "means": MEANS[name] if seen.card or name != "Card" else NO_CARD,
            "why": WHY.get((name, chip["look"]), ""),
        }
        found.append({**chip, "more": more})
    return found
