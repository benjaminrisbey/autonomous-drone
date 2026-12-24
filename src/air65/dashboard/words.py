"""How times and numbers are said on the screens, and how they are made safe to send."""

import calendar
import math
import time
from typing import Any

MINUTE, HOUR, DAY, YEAR = 60, 3600, 86400, 365.25 * 86400
MINUS = "\u2212"  # before a number below nothing
NONE = "\u2013"  # where there is no number to show


def percent(share: float) -> str:
    """A share as a whole number of hundredths: 36 %."""
    return f"{100 * share:.0f} %"


def lasting(seconds: float) -> str:
    """How long something takes: 45 s, 3 min 20 s, 42 min, 1 h 29 min, 2 days 3 h."""
    seconds = max(0, round(seconds))
    if seconds < MINUTE:
        return f"{seconds} s"
    if seconds < 10 * MINUTE:
        minutes, rest = divmod(seconds, MINUTE)
        return f"{minutes} min {rest} s" if rest else f"{minutes} min"
    minutes = round(seconds / MINUTE)  # from here on a time is rounded before its unit is chosen
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    days, hours = divmod(round(seconds / HOUR), 24)
    return f"{many(days, 'day')} {hours} h" if hours else many(days, "day")


def roughly(seconds: float) -> str:
    """A long time in the one unit that suits it: 50 minutes, 7 hours, 174 days, 4.2 years."""
    for size, unit in ((YEAR, "year"), (DAY, "day"), (HOUR, "hour"), (MINUTE, "minute")):
        if seconds >= 2 * size:
            amount = seconds / size
            return f"{amount:.1f} years" if unit == "year" else many(round(amount), unit)
    return many(round(seconds), "second")


def big(count: float) -> str:
    """A count too long to read as digits: 1.5 billion, 48 million, 131,460."""
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if count >= size:
            amount = count / size
            return f"{amount:.1f} {word}" if amount < 10 else f"{amount:.0f} {word}"
    return f"{count:,.0f}"


def many(count: int, thing: str) -> str:
    """1 day, 2 days, 1,000 drones."""
    return f"{count:,} {thing}" + ("" if count == 1 else "s")


def clock(at: float, seconds: bool = False) -> str:
    """The time of day here, as 22:14 or 22:14:05."""
    return time.strftime("%H:%M:%S" if seconds else "%H:%M", time.localtime(at))


def when(at: float, now: float) -> str:
    """The day and time, the day in words while it is near: today 22:14, yesterday 09:30,
    tomorrow 03:10, 21 Dec 18:02."""
    then, today = time.localtime(at), time.localtime(now)
    days = (
        time.mktime((*today[:3], 0, 0, 0, 0, 0, -1)) - time.mktime((*then[:3], 0, 0, 0, 0, 0, -1))
    ) / DAY
    date = f"{then.tm_mday} {time.strftime('%b', then)}"
    near = {-1: "tomorrow", 0: "today", 1: "yesterday"}
    return f"{near.get(round(days), date)} {clock(at)}"


def month_ago(seconds: float, now: float) -> str:
    """The month that it was so long ago: November 2002. From before our calendar, the year."""
    today = time.localtime(now)
    months = 12 * today.tm_year + today.tm_mon - 1 + (today.tm_mday - 1) / 31
    year, month = divmod(math.floor(months - 12 * seconds / YEAR), 12)
    return f"{calendar.month_name[month + 1]} {year}" if year > 0 else f"{1 - year} BC"


def listed(things: list[str]) -> str:
    """Track 1, Track 2 and Track 3."""
    if len(things) < 2:
        return "".join(things)
    return ", ".join(things[:-1]) + " and " + things[-1]


def clean(value: Any) -> Any:
    """The same, with None where a number is not one: JSON has no way to write nan or inf."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value
