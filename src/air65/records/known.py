"""What the pilot of a logged flight took its drone and its lens to be. The log's first line holds
both, so that the flight can be looked at again by the numbers it was flown with."""

from collections.abc import Callable
from dataclasses import asdict, replace
from typing import Any

from torch import Tensor

from air65.physics.params import AIR65, BatteryParams, ControllerParams, Drone, QuadParams, Value
from air65.vision.camera import Lens

from .flightlog import Flight


def _of_one(row: int) -> Callable[[Value], float]:
    """The number of this drone, whether it has one of its own or all have the same."""

    def number(value: Value) -> float:
        if not isinstance(value, Tensor):
            return value
        return value.expand(row + 1)[row].item() if value.dim() == 0 else value[row].item()

    return number


def told_of_drone(drone: Drone[Value], row: int) -> dict[str, Any]:
    """This one of the drones, as a log holds it."""
    number = _of_one(row)
    parts = {"quad": drone.quad, "battery": drone.battery}
    return {
        name: {k: number(v) for k, v in vars(part).items()}
        for name, part in parts.items()
        if part is not None
    } | {"controller": asdict(drone.controller)}


def told_of_lens(lens: Lens, row: int) -> dict[str, float]:
    number = _of_one(row)
    return {name: number(value) for name, value in vars(lens).items()}


def drone_in(flight: Flight) -> Drone[float]:
    """What its pilot took the drone to be. Older logs don't say: then a usual Air65."""
    if not (told := flight.start.get("drone_is")):
        return AIR65
    controller: dict[str, Any] = {
        k: tuple(v) if isinstance(v, list) else v for k, v in told["controller"].items()
    }
    battery = BatteryParams(**told["battery"]) if "battery" in told else None
    return replace(
        AIR65,
        quad=QuadParams(**told["quad"]),
        battery=battery,
        controller=ControllerParams(**controller),
    )


def lens_in(flight: Flight) -> Lens:
    """And its lens."""
    return Lens(**flight.start.get("lens", {}))
