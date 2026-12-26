"""The room that a track stands in."""

from dataclasses import dataclass

FAR_BELOW_M = 1000.0  # where spare pipes and joints are kept, out of everyone's way


@dataclass(frozen=True)
class Room:
    """x (north) runs along its length, and the origin is its middle on the floor.

    The sizes are placeholders until there is a real room to race in. Then measure that room and put
    its sizes here."""

    length_m: float = 10.0
    width_m: float = 7.0
    ceiling_m: float = 2.5

    def __post_init__(self) -> None:
        if min(self.length_m, self.width_m, self.ceiling_m) <= 0:
            raise ValueError("a room is longer, wider and higher than nothing")
