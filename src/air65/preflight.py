"""Whether a real drone is set up the way the pilot needs it to be.

    python -m air65.preflight my-drone.txt

reads what the drone's own `diff all` printed and says what doesn't fit. remote.py asks the same
before it starts the motors. The file only says what the drone was set to when it was written, so
write a new one after every change.
"""

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path

from . import crsf
from .betaflight import CENTRED, COMPUTERS_PROFILE, HIGH_US, LOW_US, RATES, channels
from .rates import COMPUTER, RATE_PROFILE_SELECT, Rates
from .settings import MASTER, READ_WITH, TUNING, UNKNOWN, Settings

FIRST_SWITCH = 4  # the four sticks come before AUX1
ARM, PREARM = 0, 36
# Modes that take the drone out of the pilot's hands, by Betaflight's permanent numbers.
WRONG_MODES = {
    1: "Angle",
    2: "Horizon",
    6: "Headfree",
    27: "Failsafe",
    35: "Flip Over After Crash",
    45: "Paralyze",
    46: "GPS Rescue",
    47: "Acro Trainer",
    49: "Launch Control",
}


def _modes_on(settings: Settings, armed: bool) -> Iterator[int]:
    """The modes that the computer's switches turn on, by the drone's `aux` lines."""
    us = [crsf.microseconds(v) for v in channels(CENTRED, armed)]
    for words in settings.commands:
        if words[0] == "aux":
            mode, channel, low, high = (int(w) for w in words[2:6])
            if low <= us[FIRST_SWITCH + channel] < high:
                yield mode


def _chosen_rates(settings: Settings) -> str | None:
    """What is wrong with the turn rates that the computer will get."""
    channel = str(RATES - FIRST_SWITCH)
    full = (channel, str(round(LOW_US - 100)), str(round(HIGH_US + 100)))
    chooses = [
        w for w in settings.commands if w[0] == "adjrange" and w[6] == str(RATE_PROFILE_SELECT)
    ]
    if [(*w[3:6], w[7]) for w in chooses] != [(*full, channel)]:
        return "it has no turn rates for the computer: paste what python -m air65.rates prints"
    values = settings.rate_values(COMPUTERS_PROFILE)
    straight = values["thr_expo"] == "0" and values["throttle_limit_type"] == "OFF"
    if Rates.of(settings, COMPUTERS_PROFILE) != COMPUTER or not straight:
        return f"rate profile {COMPUTERS_PROFILE + 1} isn't what the pilot learned with"
    return None


def complaints(settings: Settings) -> list[str]:
    """All that keeps the pilot from flying this drone. Its gains aren't in here: whether the pilot
    can cope with those takes a rehearsal."""
    wrong = []
    version = settings.version or "unknown"
    if not version.startswith(f"{READ_WITH}."):
        wrong.append(f"its Betaflight is {version}, and this only knows {READ_WITH}")

    flying, waiting = (set(_modes_on(settings, armed)) for armed in (True, False))
    if ARM not in flying or ARM in waiting:
        wrong.append("the computer's arm switch, AUX1, doesn't start and stop its motors")
    prearm = any(w[0] == "aux" and w[2] == str(PREARM) for w in settings.commands)
    if prearm:
        wrong.append("it wants a second switch before it arms (Prearm)")
    for mode, name in WRONG_MODES.items():
        if mode in flying | waiting:
            wrong.append(f"the computer's switches turn on its {name} mode")
    if rates := _chosen_rates(settings):
        wrong.append(rates)

    on = {w[1] for w in settings.commands if w[0] == "feature" and len(w) == 2}
    if "TELEMETRY" not in on:
        wrong.append("telemetry is off: type feature TELEMETRY, then save")
    wrong += [
        f"its channels are in the order {words[1]}, not AETR1234"
        for words in settings.commands
        if words[0] == "map" and words[1] != "AETR1234"
    ]
    wrong += [
        f"{name} is {settings.master[name]}, not {MASTER[name]}"
        for name in ("min_check", "max_check", "failsafe_procedure", "yaw_control_reversed")
        if settings.master[name] != MASTER[name]
    ]
    if settings.master.get("serialrx_provider", "CRSF") != "CRSF":
        wrong.append(f"its receiver speaks {settings.master['serialrx_provider']}, not CRSF")
    wrong += [
        f"{name} is {settings.tuning[name]}, which the simulator doesn't know"
        for name in UNKNOWN
        if settings.tuning[name] != TUNING[name]
    ]
    return wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("settings", type=Path, help="a file with what `diff all` printed")
    args = parser.parse_args()
    try:
        wrong = complaints(Settings.load(args.settings))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    if wrong:
        sys.exit("The pilot can't fly this drone yet:\n" + "\n".join(f"- {w}" for w in wrong))
    print("All that can be read from its settings fits the pilot.")


if __name__ == "__main__":
    main()
