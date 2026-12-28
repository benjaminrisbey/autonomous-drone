"""Whether a real drone is set up the way the pilot needs it to be.

    air65 preflight my-drone.txt
    air65 preflight my-drone.txt --policy policies/pipes.pt --circuit track1

reads what the drone's own `diff all` printed and says what doesn't fit. With a policy, simulated
drones with those settings fly it as well, as gains that are too different can't be seen from the
numbers. remote.py asks for both before it starts the motors. The file only says what the drone was
set to when it was written, so write a new one after every change.
"""

import argparse
import math
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from air65.hardware import crsf
from air65.hardware.betaflight import CENTRED, COMPUTERS_PROFILE, HIGH_US, LOW_US, RATES, channels
from air65.hardware.radio import Heard
from air65.hardware.rates import COMPUTER, RATE_PROFILE_SELECT, Rates
from air65.hardware.settings import AXES, MASTER, READ_WITH, TUNING, UNKNOWN, Settings
from air65.physics.params import AIR65, Drone, Value
from air65.physics.sim import STICK_HZ
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit import Circuits, load
from air65.tracks.ground import Place
from air65.tracks.layouts import names

from .rehearsal import Plan, rehearse

STICK_DT = 1 / STICK_HZ
START_VOLTS = 4.0  # at rest, the least to start with
FRESH_S = 1.5  # how old the drone's last word may be on the ground
THINGS_TO_SEE = 2  # joints in a picture before it may start: what the guard asks for
QUIET = (
    "Nothing is heard from the drone. Is it switched on, bound to the module, and is telemetry on?"
)
SELDOM = (
    "The link is up, but the drone says too little about itself. Set Telem Ratio in the "
    "ExpressLRS menu to 1:16 or 1:8, and look whether telemetry is on."
)
LONGEST_FAILSAFE = 15  # tenths of a second without a signal until the motors go off: the usual
REHEARSALS = 60  # flights
GUESSED = 2  # frames that a delay which nobody measured may be out, either way
MEASURED_TO = 1.0  # and one that somebody has
ENOUGH = 0.8  # of them have to get round
FIRST_SWITCH = 4  # the four sticks come before AUX1
ARM, PREARM = 0, 36
# General settings that change what a stick or a lost signal does, or how the motors are mixed.
AS_USUAL = (
    "min_check",
    "max_check",
    "failsafe_procedure",
    "yaw_control_reversed",
    "mid_rc",
    "deadband",
    "yaw_deadband",
    "rate_6pos_switch",
    "mixer_type",
)
# Modes that take the drone out of the pilot's hands, by Betaflight's permanent numbers.
WRONG_MODES = {
    1: "Angle",
    2: "Horizon",
    3: "Altitude Hold",
    6: "Headfree",
    11: "Position Hold",
    12: "Passthru",
    27: "Failsafe",
    35: "Flip Over After Crash",
    45: "Paralyze",
    46: "GPS Rescue",
    47: "Acro Trainer",
    49: "Launch Control",
    55: "Chirp",
    56: "Autopilot",
}


def drone_trouble(heard: Heard, now: float) -> str:
    """Why the drone that says this must not be started, or nothing."""
    if now - heard.mode_at > FRESH_S:
        return SELDOM if now - heard.link_at <= FRESH_S else QUIET
    if heard.failsafe:
        return "It is in failsafe: it doesn't get the sticks."
    if heard.armed:
        return "It says its motors are armed. Stop them at its own radio."
    if not heard.acro:
        return "It isn't in acro mode: a mode such as Angle is switched on."
    if heard.refuses:
        return (
            "It refuses to start its motors. Unplug its USB cable and stand it still. "
            "Betaflight's Setup tab says why."
        )
    return ""


def battery_trouble(heard: Heard, now: float, least: float = START_VOLTS) -> str:
    """Why nothing should fly with that battery, or nothing."""
    if now - heard.volts_at > FRESH_S:
        return "It hasn't said its voltage yet."
    return "" if heard.volts >= least else f"Swap it: it needs {least:.1f} V to start."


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
        return "it has no turn rates for the computer: paste what air65 rates prints"
    values = settings.rate_values(COMPUTERS_PROFILE)
    straight = values["thr_expo"] == "0" and values["throttle_limit_type"] == "OFF"
    straight = straight and values["thr_hover"] == values["thr_mid"]
    capped = any(values[f"{axis}_rate_limit"] != "1998" for axis in AXES)
    if Rates.of(settings, COMPUTERS_PROFILE) != COMPUTER or not straight or capped:
        return f"rate profile {COMPUTERS_PROFILE + 1} isn't what the pilot learned with"
    return None


def complaints(settings: Settings) -> list[str]:
    """All that keeps the pilot from flying this drone. Its gains aren't in here: whether the pilot
    can cope with those takes a rehearsal."""
    wrong = []
    version = settings.version or "unknown"
    if not version.startswith(tuple(f"{known}." for known in READ_WITH)):
        wrong.append(f"its Betaflight is {version}, and this only knows {' and '.join(READ_WITH)}")

    flying, waiting = (set(_modes_on(settings, armed)) for armed in (True, False))
    if ARM not in flying or ARM in waiting:
        wrong.append("the computer's arm switch, AUX1, doesn't start and stop its motors")
    hung = [w for w in settings.commands if w[0] == "aux" and len(w) > 7 and w[7] != "0"]
    if any(int(w[2]) in {ARM, *WRONG_MODES} for w in hung):
        wrong.append("one of its modes is switched on by another one, which this can't follow")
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
    if "-AIRMODE" in on:
        wrong.append("air mode is off: type feature AIRMODE, then save")
    if "3D" in on:
        wrong.append("its motors can turn backwards: type feature -3D, then save")
    kinds = {w[0] for w in settings.commands}
    if "rxrange" in kinds:
        wrong.append("the ranges of its sticks were changed (rxrange)")
    if any(w[0] == "rxfail" and w[1] in "0123" and w[2] != "a" for w in settings.commands):
        wrong.append("without a signal it would go on with sticks of its own (rxfail)")
    if int(settings.master.get("failsafe_delay", LONGEST_FAILSAFE)) > LONGEST_FAILSAFE:
        wrong.append("without a signal its motors run on for too long (failsafe_delay)")
    wrong += [
        f"its channels are in the order {words[1]}, not AETR1234"
        for words in settings.commands
        if words[0] == "map" and words[1] != "AETR1234"
    ]
    wrong += [
        f"{name} is {settings.master[name]}, not {MASTER[name]}"
        for name in AS_USUAL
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


def like_it(
    late_s: float,
    sticks_late_s: float | None,
    camera_deg: float,
    joint_off_m: float | None = None,
) -> Conditions:
    """What the simulated drones get, for a video that is this late and a drone that obeys this
    late, or None if nobody has measured that. The same for how far the pipes are off the plan."""
    late = late_s / STICK_DT - 1  # a picture is looked at a frame later
    if sticks_late_s is None:
        frames = max(1, math.ceil(late - 1e-6))
        told: dict[str, Any] = {"video_frames": (max(1, frames - GUESSED), frames + GUESSED)}
    else:
        # Only the whole loop was measured, so if the sticks seem to come early, the video does.
        sticks = sticks_late_s / STICK_DT
        frames, sticks = max(1, math.ceil(late + min(sticks, 0.0) - 1e-6)), max(sticks, 0.0)
        told = {
            "video_frames": (frames, frames),
            "stick_frames": (math.floor(sticks + 1e-6), math.ceil(sticks - 1e-6)),
            "measured_to": MEASURED_TO,
        }
    if joint_off_m is not None:
        told["joint_off_m"] = joint_off_m
    return replace(REAL, camera_deg=camera_deg, **told)


def rehearsed(
    drone: Drone[Value],
    plan: Plan,
    course: Circuits,
    conditions: Conditions,
    place: Place | None = None,
) -> str | None:
    """What is wrong, if too few simulated drones like this one fly this plan and land."""
    flown = rehearse(plan, course, drone, REHEARSALS, conditions, place)
    print(f"Rehearsal: {flown}")
    if flown.landed >= ENOUGH * flown.drones:
        return None
    hint = ""
    if conditions.measured_to is None:
        hint = " Nobody has measured how late it obeys: let it hover, and show the log to air65 fit"
    return f"only {flown}{hint}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("settings", type=Path, help="a file with what `diff all` printed")
    parser.add_argument("--policy", type=Path, help="have simulated drones fly this as well")
    parser.add_argument("--slowly", action="store_true", help="or have them fly without a policy")
    parser.add_argument("--circuit", choices=names(), default="track1")
    parser.add_argument("--laps", type=int, default=3, help="0 to only hover")
    parser.add_argument("--late-ms", type=float, default=40.0, help="how late the video is")
    parser.add_argument(
        "--loop-ms", type=float, help="from the sticks to the video, as fit.py says"
    )
    parser.add_argument("--camera-deg", type=float, default=REAL.camera_deg)
    args = parser.parse_args()
    try:
        settings = Settings.load(args.settings)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    wrong = complaints(settings)
    if args.policy or args.slowly:
        sticks_late_s = None if args.loop_ms is None else (args.loop_ms - args.late_ms) / 1000
        conditions = like_it(args.late_ms / 1000, sticks_late_s, args.camera_deg)
        drone = replace(AIR65, controller=settings.controller())
        plan, course = Plan(args.policy, args.laps), load([args.circuit])
        if failed := rehearsed(drone, plan, course, conditions):
            wrong.append(failed)
    if wrong:
        sys.exit("The pilot can't fly this drone yet:\n" + "\n".join(f"- {w}" for w in wrong))
    print("All that can be read from its settings fits the pilot.")


if __name__ == "__main__":
    main()
