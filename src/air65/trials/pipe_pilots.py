"""The trained pilots that race round pipes: those in policies/, or the newest one there is.

A training that did well leaves its pilot in runs/latest/: pipes.pt, and pipes.json with the drone
it learned to fly, how late its pictures and sticks were, and what it can see. It only flies well if
it gets all that back, so a pilot that this code can't give it to is refused.
"""

import hashlib
import json
from collections.abc import Collection
from dataclasses import dataclass, replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from air65.navigation.joint_sight import JointSight
from air65.paths import SAVED
from air65.physics.params import AIR65, ControllerParams, Drone, Value
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, Conditions, MakesLink
from air65.tracks.circuit_race import CircuitRace

NEWEST = Path("runs/latest")
# The same for the tracks to start with. It is in a folder of its own because the ground station
# offers what is in the other one to a real drone, and this one races.
NEWEST_STARTER = Path("runs/latest-starter")
PIPE_PILOT = SAVED / "pipes.pt"  # practised on the two real tracks
ANY_PIPE_PILOT = SAVED / "any-pipes.pt"  # and this one on made-up tracks as well


@dataclass(frozen=True)
class PipePilot:
    policy: Policy
    name: str  # to finish "flown by" with
    drone: Drone[Value] = AIR65
    conditions: Conditions = REAL
    by_camera: bool = False  # it knows only what can be worked out from the joints it sees

    @property
    def link(self) -> MakesLink[CircuitRace]:
        """What stands between it and the drones."""
        return JointSight if self.by_camera else CircuitLink

    @classmethod
    def saved(cls, path: Path) -> "PipePilot":
        return cls(Policy.load(path, CIRCUIT_LOOK), path.name)

    @classmethod
    def newest(cls, circuits: Collection[str], folder: Path = NEWEST) -> "PipePilot":
        """Raises an OSError if there is none, and a ValueError if it can't fly these circuits as it
        learned to."""
        told = json.loads((folder / "pipes.json").read_text(encoding="utf-8"))
        weights = (folder / "pipes.pt").read_bytes()
        try:
            if hashlib.sha256(weights).hexdigest() != told["policy_sha256"]:
                raise ValueError("pipes.pt is not the policy that pipes.json is about")
            if missing := set(circuits) - set(told["circuits"]):
                raise ValueError(f"it never practised on {', '.join(sorted(missing))}")
            written = datetime.fromisoformat(told["written"]).astimezone()
            by_camera = told["by_camera"]
            return cls(
                Policy.load(BytesIO(weights), CIRCUIT_LOOK),
                f"{told['name']} of {written.day} {written:%B}{', by camera' * by_camera}",
                replace(AIR65, controller=ControllerParams(**_pairs(told["controller"]))),
                Conditions(**_pairs(told["conditions"])),
                by_camera,
            )
        except KeyError as error:
            raise ValueError(f"pipes.json doesn't say {error}") from error
        except TypeError as error:  # a setting that this code knows nothing about
            raise ValueError(f"pipes.json asks for something unknown: {error}") from error
        except RuntimeError as error:
            raise ValueError(f"pipes.pt is another kind of policy: {error}") from error


def _pairs(settings: dict[str, Any]) -> dict[str, Any]:
    """JSON has no tuples, and the settings have no lists."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()}
