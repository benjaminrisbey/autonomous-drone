"""Turns the drone's motors slowly, one at a time, to see that each is plugged in where it belongs.

A drone with two motors swapped flips over as it takes off. This goes through the command line of
Betaflight, over the drone's USB plug, with the battery in. Each motor turns only when someone
presses Enter, at about the speed it idles at, and stops by itself after TURNS_S.
"""

import argparse
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path

from air65.leaving import leave_when_killed

from .module import Port
from .radio import open_port

PLACES = ("rear right", "front right", "rear left", "front left")  # Betaflight's motors 1 to 4
SLOW, STILL = 1060, 1000  # as Betaflight counts it, up to 2000
ALL = 255
TURNS_S = 2.0
ANSWERS_S = 3.0
OPENED_S = 0.3  # a second prompt may follow the first
LEAST_V = 3.5  # with less the battery isn't in, or is nearly empty

BEFORE = """Before you start:
- Tape the drone down flat on a table by its frame, right way up, so that it can't lift or slide.
- Keep fingers, hair and sleeves away from the propellers, and wear glasses.
- Its battery is in, and you can reach the battery's plug from behind. Pulling it stops everything.
- Take a strip of tissue about 20 cm long. Hold it by its far end, with its tip above the propeller
  that turns: it should be drawn down towards the drone, not blown away."""


class CommandLine:
    """Betaflight's command line."""

    def __init__(self, port: Port) -> None:
        self._port = port
        self.ask("#")  # opens it, or is a remark if it was open
        time.sleep(OPENED_S)
        self._port.read(self._port.in_waiting)

    def ask(self, line: str) -> str:
        """What it answers, up to its next prompt."""
        self._port.write(line.encode() + b"\n")
        said, gives_up = b"", time.monotonic() + ANSWERS_S
        while not said.endswith(b"\n# "):
            if time.monotonic() > gives_up:
                raise TimeoutError("the drone doesn't answer. Is Betaflight's page still open?")
            said += self._port.read(self._port.in_waiting)
            time.sleep(0.002)
        return said.decode("utf-8", "replace")

    def volts(self) -> float:
        for line in self.ask("status").splitlines():
            if line.startswith("Voltage:"):
                return float(line.split()[1].rstrip("V"))
        raise ValueError("the drone doesn't say how full its battery is")

    def turn(self, motor: int, for_s: float) -> None:
        try:
            self.ask(f"motor {motor} {SLOW}")
            time.sleep(for_s)
        finally:
            self.stop()

    def stop(self) -> None:
        self._port.write(f"motor {ALL} {STILL}\n".encode())
        time.sleep(0.05)
        self._port.read(self._port.in_waiting)


def look(drone: CommandLine, ask: Callable[[str], str]) -> Iterator[str]:
    """Turns each motor for someone who watches, and says what is wrong."""
    for motor, place in enumerate(PLACES):
        said = "r"
        while said == "r":
            ask(f"\nEnter turns the motor that should be {place}, for {TURNS_S:.0f} seconds. ")
            drone.turn(motor, TURNS_S)
            said = ask(f"Did the {place} one turn, and no other? y, n, or r to repeat: ")
        if said != "y":
            other = ask("Which turned instead, or none? ")
            yield f"where {place} should turn: {other or 'not said'}"
        elif ask("Was the tissue drawn down towards the drone? y or n: ") != "y":
            yield f"{place} turns the wrong way round"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=Path, help="the drone's serial port, if it isn't found")
    args = parser.parse_args()
    leave_when_killed()
    found = [args.port] if args.port else sorted(Path("/dev/serial/by-id").glob("*Betaflight*"))
    if len(found) != 1:
        sys.exit(f"{len(found)} drones on USB: plug one in, or say which with --port")
    print(BEFORE)
    if input("\nType ready when all of that is so: ").strip().lower() != "ready":
        sys.exit("Nothing turned.")
    try:
        with closing(open_port(str(found[0]), 115200)) as port:
            drone = CommandLine(port)
            try:
                if (volts := drone.volts()) < LEAST_V:
                    sys.exit(f"The battery isn't in, or is nearly empty: {volts} V")
                print(f"The battery has {volts} V")
                wrong = list(look(drone, lambda text: input(text).strip().lower()))
            finally:
                drone.stop()
                port.write(b"exit\n")  # restarts the drone, which also stops its motors
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print("\nUnplug the battery now.")
    if wrong:
        sys.exit("DON'T FLY IT YET:\n" + "\n".join(f"- {line}" for line in wrong))
    print("All four are where they belong and turn the right way.")


if __name__ == "__main__":
    main()
