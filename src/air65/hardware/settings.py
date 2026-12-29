"""What a real drone is set to, from what its `diff all` printed.

`diff all` in Betaflight's command line only lists what isn't at its default, so the defaults have
to be known too. Those, and what each number means, are from the source of Betaflight 4.5.3, and of
the 2026.6.0 that BETAFPV's own build is made from. What 2026.6 calls something else is kept here
under the names of 4.5.
"""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from air65.physics.params import AIR65, FACTORY_TUNE, ControllerParams, Drone

READ_WITH = ("4.5", "2026.6")  # the versions whose numbers these are

# Betaflight's units in ours, which are those of flight_core: PTERM_SCALE, ITERM_SCALE, DTERM_SCALE
# and FEEDFORWARD_SCALE / 100, over its mixer's 1000.
P_UNIT, I_UNIT, D_UNIT, F_UNIT = 0.032029e-3, 0.244381e-3, 0.000529e-3, 0.00013754e-3
YAW_I_TIMES = 2.5

AXES = ("roll", "pitch", "yaw")


def _each(name: str, *values: int) -> dict[str, str]:
    """One value for roll, pitch and yaw, by the names they have in the command line."""
    return {f"{name}_{axis}": str(v) for axis, v in zip(AXES, values, strict=True)}


MASTER = {
    "dshot_idle_value": "550",
    "dshot_bidir": "OFF",
    "yaw_motors_reversed": "OFF",
    "yaw_control_reversed": "OFF",
    "min_check": "1050",
    "max_check": "1900",
    "failsafe_procedure": "DROP",
    "mid_rc": "1500",
    "deadband": "0",
    "yaw_deadband": "0",
    "rate_6pos_switch": "OFF",
    "mixer_type": "LEGACY",
}
TUNING = (
    _each("p", 45, 47, 45)
    | _each("i", 80, 84, 80)
    | _each("d", 40, 46, 0)
    | _each("d_min", 30, 34, 0)
    | _each("f", 120, 125, 120)
    | {
        "iterm_limit": "400",
        "iterm_relax_cutoff": "15",
        "pidsum_limit": "500",
        "pidsum_limit_yaw": "400",
        "tpa_mode": "D",
        "tpa_rate": "65",
        "tpa_breakpoint": "1350",
        "dyn_idle_min_rpm": "0",
        "motor_output_limit": "100",
        "thrust_linear": "0",
        "use_integrated_yaw": "OFF",
        # Only newer versions have these two.
        "tpa_curve_type": "CLASSIC",
        "landing_disarm_threshold": "0",
    }
)
_RATES = (("rc_rate", "7"), ("srate", "67"), ("expo", "0"), ("rate_limit", "1998"))
RATE_PROFILE = {f"{axis}_{name}": v for axis in AXES for name, v in _RATES} | {
    "rates_type": "ACTUAL",
    "thr_mid": "50",
    "thr_expo": "0",
    "thr_hover": "50",  # only newer versions have it
    "throttle_limit_type": "OFF",
}
# What the simulator's flight controller can't do. It is only like the drone's without these.
UNKNOWN = (
    "tpa_mode",
    "use_integrated_yaw",
    "motor_output_limit",
    "thrust_linear",
    "tpa_curve_type",
    "landing_disarm_threshold",
)
# What newer versions call other things, or count in another way: see _in_old_names().
NEW_NAMES = {"motor_idle", "iterm_windup"} | {f"d_max_{axis}" for axis in AXES}
WINDUP = "80"  # percent of the PID sum's limit that the I term may reach, in newer versions
# How many words these lines have at the least. Other parts of the program count on them.
WORDS = {"aux": 6, "adjrange": 8, "map": 2, "feature": 2, "rxfail": 3}


def _whole(words: tuple[str, ...]) -> bool:
    """Whether a line of the listing has all that belongs in it."""
    kind, least = words[0], WORDS.get(words[0], 1)
    if kind == "set":
        known = (
            words[1] in NEW_NAMES.union(MASTER, TUNING, RATE_PROFILE) if len(words) > 1 else True
        )
        return words[2:3] == ("=",) and (len(words) > 3 or not known)
    numbers = words[1:least] if kind in ("aux", "adjrange") else ()
    return len(words) >= least and all(w.isdigit() for w in numbers)


def is_newer(version: str | None) -> bool:
    """Whether this is a Betaflight that is numbered by its year, which came after 4.5."""
    return version is not None and int(version.split(".")[0]) >= 2025


def _in_old_names(tuning: Mapping[str, str]) -> dict[str, str]:
    """A PID profile of a newer version, as 4.5 would have it. There `d` was the most that D can
    be, and `d_min` what it usually is. Now `d` is what it usually is, and `d_max` the most. The
    I term's limit had a number of its own, and is a part of the PID sum's limit now."""
    old = dict(tuning)
    for axis in AXES:
        usual = old.pop(f"d_{axis}", TUNING[f"d_min_{axis}"])
        most = old.pop(f"d_max_{axis}", TUNING[f"d_{axis}"])
        old |= {f"d_min_{axis}": usual, f"d_{axis}": max(usual, most, key=int)}
    part = int(old.pop("iterm_windup", WINDUP))
    for i_limit, limit in (
        ("iterm_limit", "pidsum_limit"),
        ("iterm_limit_yaw", "pidsum_limit_yaw"),
    ):
        old[i_limit] = str(part * int(old.get(limit, TUNING[limit])) // 100)
    return old


@dataclass(frozen=True)
class Settings:
    version: str | None
    commands: tuple[tuple[str, ...], ...]  # the lines that aren't about one value, in words
    master: Mapping[str, str]
    tuning: Mapping[str, str]  # of the PID profile in use
    rate_profiles: Mapping[int, Mapping[str, str]]  # only what isn't at its default
    rate_profile: int  # the one in use

    @classmethod
    def read(cls, text: str) -> "Settings":
        lines = [line.strip() for line in text.splitlines()]
        words = [tuple(line.split()) for line in lines if line and not line.startswith("#")]
        # What isn't in it counts as being at its default, so a listing that was cut off would
        # pass for that of another drone. Its last line is always the same.
        whole = ("defaults", "nosave") in words and words[-1] == ("save",)
        if not whole or not any(w[0] == "rateprofile" for w in words):
            raise ValueError("this isn't all that `diff all` prints")
        if cut := next((line for line in words if not _whole(line)), None):
            raise ValueError(f"this line of `diff all` isn't whole: {' '.join(cut)}")
        commands, master = [], {}
        # Only newer versions have battery profiles.
        in_use = {"profile": 0, "rateprofile": 0, "battery_profile": 0}
        kept: dict[str, dict[int, dict[str, str]]] = {kind: {} for kind in in_use}
        values = master
        for line in words:
            if line[0] in kept and len(line) == 2:
                # The last line of each kind says which one is in use.
                in_use[line[0]] = number = int(line[1])
                values = kept[line[0]].setdefault(number, {})
            elif line[0] == "set":
                values[line[1]] = " ".join(line[3:])
            else:
                commands.append(line)
        version = re.search(r"^# Betaflight / .*? (\d+\.\d+\.\d+)", text, re.MULTILINE)
        number = version[1] if version else None
        tuning = kept["profile"].get(in_use["profile"], {})
        if is_newer(number):
            tuning = _in_old_names(tuning)
            if idle := master.pop("motor_idle", None):
                master["dshot_idle_value"] = idle
        return cls(
            number,
            tuple(commands),
            MASTER | master,
            TUNING | tuning,
            kept["rateprofile"],
            in_use["rateprofile"],
        )

    @classmethod
    def load(cls, path: Path) -> "Settings":
        return cls.read(path.read_text(encoding="utf-8-sig", errors="replace"))

    def rate_values(self, profile: int) -> Mapping[str, str]:
        """All there is to a rate profile, counted from 0."""
        return RATE_PROFILE | self.rate_profiles.get(profile, {})

    def controller(self, drone: Drone[float] = AIR65) -> ControllerParams:
        """The simulator's flight controller, set like the drone's, at the computer's rates.

        Its filters are simpler than Betaflight's, so their settings stay those of FACTORY_TUNE.
        Betaflight moves D between two values as the drone moves, and this takes the middle."""

        def number(name: str) -> int:
            return int(self.tuning[name])

        def three(name: str, unit: float) -> tuple[float, float, float]:
            roll, pitch, yaw = (unit * number(f"{name}_{axis}") for axis in AXES)
            return roll, pitch, yaw

        most, rest = three("d", D_UNIT), three("d_min", D_UNIT)
        i = three("i", I_UNIT)
        i_limit = number("iterm_limit")
        i_limit_yaw = int(self.tuning.get("iterm_limit_yaw", i_limit))
        return replace(
            FACTORY_TUNE,
            kp=three("p", P_UNIT),
            ki=(i[0], i[1], i[2] * YAW_I_TIMES),
            kd=tuple((a + b) / 2 if 0 < b < a else a for a, b in zip(most, rest, strict=True)),
            kf=three("f", F_UNIT),
            i_limit=(i_limit / 1000, i_limit / 1000, i_limit_yaw / 1000),
            output_limit=(number("pidsum_limit") / 1000,) * 2
            + (number("pidsum_limit_yaw") / 1000,),
            max_rate_dps=AIR65.controller.max_rate_dps,
            center_dps=AIR65.controller.center_dps,
            expo=AIR65.controller.expo,
            iterm_relax_cutoff_hz=float(number("iterm_relax_cutoff")),
            tpa_rate=number("tpa_rate") / 100,
            tpa_breakpoint=(number("tpa_breakpoint") - 1000) / 1000,
            motor_idle=self._idle(drone),
            props_out=self.master["yaw_motors_reversed"] == "ON",
        )

    def _idle(self, drone: Drone[float]) -> float:
        """The least a motor is told while it runs. With dynamic idle, for which the motors have to
        tell their speed, Betaflight gives as much as keeps the propellers at a speed instead, and
        this is what that takes in still air."""
        rpm = 100 * int(self.tuning["dyn_idle_min_rpm"])
        if rpm and self.master["dshot_bidir"] == "ON":
            speed = rpm / drone.quad.full_rotor_speed_rpm
            return speed ** (1 / drone.quad.command_exponent)
        return int(self.master["dshot_idle_value"]) / 10000


def built(numbers: Mapping[str, float], settings: Settings | None) -> Drone[float]:
    """An Air65 with these settings, and with the numbers that fit.py found for this very one."""
    quad, battery = AIR65.quad, AIR65.battery
    for name, value in numbers.items():
        if name in vars(quad):
            quad = replace(quad, **{name: float(value)})
        elif battery is not None and name in vars(battery):
            battery = replace(battery, **{name: float(value)})
        else:
            raise ValueError(f"a drone has no {name}")
    drone = replace(AIR65, quad=quad, battery=battery)
    return replace(drone, controller=settings.controller(drone)) if settings else drone


def described(path: Path) -> Drone[float]:
    """The drone that a setup file for remote.py describes."""
    told = tomllib.loads(path.read_text(encoding="utf-8"))
    settings = Settings.load(path.parent / told["settings"]) if "settings" in told else None
    return built(told.get("drone", {}), settings)
