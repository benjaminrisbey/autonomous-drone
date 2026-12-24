"""What a setup file says about a real drone, the room it flies in and this computer."""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from air65.physics.params import Drone
from air65.tracks.circuit import Circuits, load
from air65.tracks.course import Room, Tracks, placed
from air65.tracks.ground import Place
from air65.vision.camera import Lens

from .pipes import Measured
from .receiver import Source
from .settings import Settings, built

STICKS_LATE_S = 0.015  # from sending sticks until the drone obeys, as in training
WORST_JOINT_M = 0.1  # with pipes further off than this, the plan is of no use
GATE = ("north_m", "east_m", "height_m", "heading_deg")  # what the setup file says of each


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
    gates: Tracks | None = None  # those that stand in the room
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
        radio, place, gates = told["radio"], told.get("start"), told.get("gates")
        video = dict(told["video"])
        loop_s = video.pop("loop_s", None)
        room = Room(**told.get("room", {}))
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
            room,
            (place["north_m"], place["east_m"], place["heading_deg"]) if place else None,
            path.parent / told["settings"] if "settings" in told else None,
            placed(room, [tuple(gate[name] for name in GATE) for gate in gates]) if gates else None,
            loop_s,
            told.get("drone", {}),
            off,
            Measured.read(path.parent / measured) if measured else None,
        )
