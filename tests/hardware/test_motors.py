from collections.abc import Callable

import pytest

from air65.hardware import motors
from air65.hardware.motors import PLACES, SLOW, STILL, CommandLine, look


class Drone:
    """A serial port with Betaflight's command line behind it."""

    def __init__(self, silent: bool = False, volts: str = "4.18") -> None:
        self.turning = [STILL] * 4
        self.turned: list[list[int]] = []
        self.silent, self.volts, self._out = silent, volts, b""

    @property
    def in_waiting(self) -> int:
        return len(self._out)

    def read(self, size: int, /) -> bytes:
        said, self._out = self._out[:size], self._out[size:]
        return said

    def write(self, data: bytes, /) -> int:
        for line in data.decode().splitlines():
            words = line.split()
            if words[0] == "motor":
                which = range(4) if words[1] == "255" else [int(words[1])]
                for motor in which:
                    self.turning[motor] = int(words[2])
                self.turned.append(list(self.turning))
            if not self.silent:
                told = f"Voltage: {self.volts}V (1S battery - OK)" if line == "status" else ""
                self._out += f"{line}\r\n{told}\r\n# ".encode()
        return len(data)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(motors, "TURNS_S", 0.0)
    monkeypatch.setattr(motors, "ANSWERS_S", 0.1)
    monkeypatch.setattr(motors, "OPENED_S", 0.0)


def answers(*said: str) -> Callable[[str], str]:
    waiting = iter(said)
    return lambda _: next(waiting)


def test_each_motor_turns_alone_and_stops():
    drone = Drone()
    assert list(look(CommandLine(drone), answers(*["", "y", "y"] * 4))) == []
    assert drone.turning == [STILL] * 4
    for motor in range(4):
        alone = [SLOW if other == motor else STILL for other in range(4)]
        assert drone.turned[2 * motor : 2 * motor + 2] == [alone, [STILL] * 4]


def test_what_is_wrong_is_said():
    said = ["", "n", "front left"] + ["", "r", "", "y", "n"] + ["", "y", "y"] * 2
    wrong = list(look(CommandLine(Drone()), answers(*said)))
    assert wrong == [
        f"where {PLACES[0]} should turn: front left",
        f"{PLACES[1]} turns the wrong way round",
    ]


def test_a_motor_stops_if_the_drone_goes_quiet():
    drone = Drone()
    line = CommandLine(drone)
    drone.silent = True
    with pytest.raises(TimeoutError):
        line.turn(2, 0.0)
    assert drone.turning == [STILL] * 4


def test_it_reads_the_battery():
    assert CommandLine(Drone(volts="0.69")).volts() == 0.69


def test_a_drone_that_says_nothing_is_given_up():
    with pytest.raises(TimeoutError, match="Betaflight's page"):
        CommandLine(Drone(silent=True))
