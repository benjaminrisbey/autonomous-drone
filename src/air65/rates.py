"""How fast the drone turns for a given stick, and a settings profile for flights by computer.

The policies learned with the turn rates of the first Air65. A drone with others, like the Racing
II, turns at another speed for the same stick, and most policies can't fly that. Betaflight keeps
several rate profiles and can choose one by a radio channel, so the computer gets a profile of its
own, and flights by hand keep the rates they had.

    python -m air65.rates my-drone.txt

reads what the drone's own `diff all` printed and prints what to paste into Betaflight's command
line. It changes nothing itself, and refuses if something it needs is already in use.
"""

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .betaflight import CENTRED, COMPUTERS_PROFILE, RATES, Sticks
from .params import AIR65

CHECKED_WITH = "4.5.3"  # the Betaflight whose source this was checked against
HAND, SPARE = 0, 1  # rate profiles, counted from 0 as the command line does
RATE_PROFILE_SELECT = 12  # Betaflight's number for "this channel chooses the rate profile"
AXES = ("roll", "pitch", "yaw")
Three = tuple[int, int, int]


@dataclass(frozen=True)
class Rates:
    """A rate profile, in the units of Betaflight's command line."""

    kind: str  # "ACTUAL" or "BETAFLIGHT"
    rc_rate: Three
    srate: Three
    expo: Three

    def dps(self, stick: float, axis: int) -> float:
        """Degrees a second for a stick from -1 to 1."""
        x, size = stick, abs(stick)
        rc, srate, expo = (v[axis] / 100 for v in (self.rc_rate, self.srate, self.expo))
        if self.kind == "ACTUAL":
            centre, most = 1000 * rc, 1000 * srate
            return x * centre + max(0.0, most - centre) * size * (x**5 * expo + x * (1 - expo))
        x = x * size**3 * expo + x * (1 - expo)
        if rc > 2:
            rc += 14.54 * (rc - 2)
        return 200 * rc * x / min(1.0, max(0.01, 1 - size * srate))

    def stick_for(self, dps: float, axis: int) -> float:
        """The stick that asks for this, or full stick if none does."""
        low, high = 0.0, 1.0
        for _ in range(30):
            middle = (low + high) / 2
            if self.dps(middle, axis) < abs(dps):
                low = middle
            else:
                high = middle
        return high if dps >= 0 else -high

    def settings(self) -> list[str]:
        lines = [f"set rates_type = {self.kind}"]
        for name, values in (("rc_rate", self.rc_rate), ("srate", self.srate), ("expo", self.expo)):
            lines += [f"set {axis}_{name} = {v}" for axis, v in zip(AXES, values, strict=True)]
        return lines


def _whole(values: tuple[float, float, float], unit: float) -> Three:
    steps = tuple(round(v / unit) for v in values)
    if any(abs(s * unit - v) > 1e-6 for s, v in zip(steps, values, strict=True)):
        raise ValueError(f"Betaflight can't be set to {values}, only to steps of {unit}")
    return steps


# What the policies learned with.
COMPUTER = Rates(
    "ACTUAL",
    rc_rate=_whole(AIR65.controller.center_dps, 10),
    srate=_whole(AIR65.controller.max_rate_dps, 10),
    expo=_whole(AIR65.controller.expo, 0.01),
)
# What an Air65 II Racing comes with (whooptool.com/samples/air65ii-racing).
RACING_II = Rates("BETAFLIGHT", (110, 100, 110), (65, 70, 60), (3, 3, 0))


def as_flown(sticks: Sticks, profile: int, by_hand: Rates = RACING_II) -> Sticks:
    """The sticks that make the simulator, which only knows the computer's rates, turn as fast as a
    drone does with these sticks and that profile."""
    if profile == COMPUTERS_PROFILE or sticks == CENTRED:
        return sticks
    roll, pitch, yaw = (
        COMPUTER.stick_for(by_hand.dps(stick, axis), axis) for axis, stick in enumerate(sticks[:3])
    )
    return (roll, pitch, yaw, sticks[3])


def _uses(words: list[str], channel: int) -> bool:
    """Whether a line of `diff all` gives this switch channel a job."""
    kind, numbers = words[0], [int(w) for w in words[1:] if w.lstrip("-").isdigit()]
    if kind == "aux" and len(numbers) >= 5:  # place, mode, channel, from, to
        return numbers[2] == channel and numbers[3] < numbers[4]
    if kind == "adjrange" and len(numbers) >= 7:  # place, 0, channel, from, to, job, channel
        return channel in (numbers[2], numbers[6]) and numbers[3] < numbers[4]
    if kind == "vtx" and len(numbers) >= 7:  # place, channel, band, channel, power, from, to
        return numbers[1] == channel and numbers[5] < numbers[6]
    return False


def to_paste(diff: str) -> list[str]:
    """Command lines that give this drone a rate profile for the computer."""
    lines = [line.strip() for line in diff.splitlines()]
    if "defaults nosave" not in lines or not any(re.match(r"rateprofile \d", x) for x in lines):
        raise ValueError("this isn't all that `diff all` prints")
    profiles: dict[int, list[str]] = {}
    current, chosen, places = None, HAND, set()
    channel = RATES - 4  # switch channels are counted from 0 after the four sticks
    for line in lines:
        words = line.split()
        if not words or words[0].startswith("#"):
            continue
        if words[0] == "rateprofile":
            current = chosen = int(words[1])  # the last such line says which one is in use
        elif words[0] == "profile":
            current = None
        elif words[0] == "set" and current is not None:
            if not words[1].startswith("rateprofile_name"):
                profiles.setdefault(current, []).append(line)
        elif words[0] == "adjrange":
            places.add(int(words[1]))
            if words[6] == str(RATE_PROFILE_SELECT):
                raise ValueError("a channel already chooses the rate profile on this drone")
        if _uses(words, channel):
            raise ValueError(f"AUX{channel + 1} already has a job on this drone: {line}")
    if chosen != HAND:
        raise ValueError(f"this drone flies with rate profile {chosen + 1}, and not with the first")
    for taken in (SPARE, COMPUTERS_PROFILE):
        if profiles.get(taken):
            raise ValueError(f"rate profile {taken + 1} isn't empty on this drone")
    place = next(i for i in range(30) if i not in places)

    version = re.search(r"^# Betaflight / .*? (\d+\.\d+\.\d+)", diff, re.MULTILINE)
    found = version[1] if version else "an unknown version"
    return [
        *([] if found == CHECKED_WITH else [f"# Checked with {CHECKED_WITH}, but this is {found}"]),
        # A radio that leaves the channel in the middle gets the second profile: the same as the
        # first.
        f"rateprofile {SPARE}",
        *profiles.get(HAND, []),
        f"rateprofile {COMPUTERS_PROFILE}",
        *COMPUTER.settings(),
        "set thr_mid = 50",
        "set thr_expo = 0",
        "set throttle_limit_type = OFF",
        f"adjrange {place} 0 {channel} 900 2100 {RATE_PROFILE_SELECT} {channel}",
        f"rateprofile {HAND}",
        "save",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("diff", type=Path, help="a file with what the drone's `diff all` printed")
    args = parser.parse_args()
    try:
        print("\n".join(to_paste(args.diff.read_text(encoding="utf-8-sig", errors="replace"))))
    except (OSError, ValueError) as error:
        sys.exit(f"Nothing to paste: {error}")


if __name__ == "__main__":
    main()
