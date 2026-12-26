"""What a setup file says about a real drone, the room it flies in and this computer."""

import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from air65.physics.params import Drone
from air65.tracks.circuit import Circuits, load
from air65.tracks.room import Room
from air65.tracks.ground import Place
from air65.vision.camera import Lens

from .pipes import Measured
from .receiver import Source
from .settings import Settings, built

STICKS_LATE_S = 0.015  # from sending sticks until the drone obeys, as in training
WORST_JOINT_M = 0.1  # with pipes further off than this, the plan is of no use
START = ("north_m", "east_m", "heading_deg")  # what the setup file says of where it stands
# What a setup file can say, by its tables. What is said of the drone is checked by built().
CAN_SAY: dict[str, Collection[str]] = {
    "video": [*(f.name for f in fields(Source)), "loop_s"],
    "radio": ("port", "baud"),
    "lens": [f.name for f in fields(Lens)],
    "room": [f.name for f in fields(Room)],
    "start": START,
    "pipes": ("joint_off_m", "measured"),
}
MUST_SAY = {"video": ("input",), "radio": ("port", "baud"), "start": START}


@dataclass(frozen=True)
class Setup:
    """What has to be said about the drone, the room and this computer. See real.example.toml."""

    source: Source
    port: str
    baud: int
    lens: Lens
    room: Room
    place: Place | None
    settings: Path | None  # what the drone's `diff all` printed
    loop_s: float | None = None  # from sending sticks to seeing what they did, once fit.py says
    numbers: Mapping[str, float] = field(default_factory=dict)  # and what it found of the drone
    joint_off_m: float | None = None  # typical error in where the plan has each pipe joint
    measured: Measured | None = None  # where the joints really are, once that was measured

    @property
    def drone(self) -> Drone[float]:
        return built(self.numbers, Settings.load(self.settings) if self.settings else None)

    @property
    def sticks_late_s(self) -> float:
        """What the loop takes beyond the video, or the usual if nobody has measured it."""
        return STICKS_LATE_S if self.loop_s is None else self.loop_s - self.source.late_s

    def pipes(self, circuit: str) -> tuple[Circuits, float | None]:
        """This circuit as it stands in the room, as well as anyone knows, and the typical error
        of its joints, if that was said."""
        plan = load([circuit])
        if self.measured and self.measured.circuit == circuit:
            return plan.standing(self.measured.joints[None]), self.measured.off_m
        return plan, self.joint_off_m

    @classmethod
    def read(cls, path: Path) -> "Setup":
        told = tomllib.loads(path.read_text(encoding="utf-8"))
        _check(told, path.name)
        radio, place = told["radio"], told.get("start")
        video = dict(told["video"])
        loop_s = video.pop("loop_s", None)
        pipes = told.get("pipes", {})
        off, measured = pipes.get("joint_off_m"), pipes.get("measured")
        if off is not None and not 0 < off <= WORST_JOINT_M:
            raise ValueError(
                f"joint_off_m is {off}: it is in metres, more than 0 and at most {WORST_JOINT_M}"
            )
        return cls(
            Source(**video),
            radio["port"],
            radio["baud"],
            Lens(**told.get("lens", {})),
            Room(**told.get("room", {})),
            (place["north_m"], place["east_m"], place["heading_deg"]) if place else None,
            path.parent / told["settings"] if "settings" in told else None,
            loop_s,
            told.get("drone", {}),
            off,
            Measured.read(path.parent / measured) if measured else None,
        )


def _check(told: dict[str, Any], name: str) -> None:
    """Raises a ValueError if a setup file says something that nothing here reads, such as a word
    that is misspelt, or leaves out what is needed. A flight would else go by the usual numbers."""
    for word, value in told.items():
        if word not in ("settings", "drone", *CAN_SAY):
            what = f"[{word}]" if isinstance(value, dict) else word
            raise ValueError(f"{name} says {what}, which means nothing here")
        if word != "settings" and not isinstance(value, dict):
            raise ValueError(f"{name} has {word} as a value, and it is the name of a table")
    for table, words in CAN_SAY.items():
        if unknown := [word for word in told.get(table, {}) if word not in words]:
            raise ValueError(f"{name} says {unknown[0]} in [{table}], which means nothing there")
    for table, words in MUST_SAY.items():
        if table == "start" and table not in told:
            continue
        if missing := [word for word in words if word not in told.get(table, {})]:
            raise ValueError(f"{name} doesn't say {missing[0]} in [{table}]")
