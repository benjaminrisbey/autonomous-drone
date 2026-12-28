"""Shows an ExpressLRS radio module's settings over USB, sets them for flights, and pairs a drone.

They are what a handheld radio offers in its ExpressLRS menu, asked for in the same way: with CRSF's
parameter frames. The module needs its CRSF pins on the USB plug for that, see the README. Nothing
here sends sticks, so no drone can start its motors by it.
"""

import argparse
import struct
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from . import crsf
from .radio import open_port
from .setup import Setup

ASK_AGAIN_S = 0.25  # an answer can get lost
PATIENCE_S = 5.0  # it tries one speed after another until it understands us, which takes seconds
SETTLED_S = 0.5  # it writes a new setting down between two packets
PAIR_AGAIN_S = 6.0  # a call to drones lasts about a second, and then one needs a moment to answer
PAIRING_S = 120.0

SELECTION, FOLDER, INFO, COMMAND = 9, 11, 12, 13  # the kinds of parameters that are of use here
CLICK = 1  # what a handset writes to a command to have it done

# What flights need. The power comes first, so that nothing else is done at a higher one.
FOR_FLIGHTS = (
    ("Max Power", "10"),  # mW. More needs firmware for Europe there, which listens before it sends
    ("Dynamic", "Off"),
    ("Packet Rate", "250Hz"),  # the most that it does at 115200 baud
    ("Telem Ratio", "1:8"),
    ("Switch Mode", "Wide"),
    ("Model Match", "Off"),
)


class Port(Protocol):
    """What is used of a serial.Serial."""

    @property
    def in_waiting(self) -> int: ...
    def read(self, size: int, /) -> bytes: ...
    def write(self, data: bytes, /) -> int | None: ...


@dataclass(frozen=True)
class Device:
    name: str
    version: str
    parameters: int


@dataclass(frozen=True)
class Parameter:
    number: int
    kind: int
    name: str
    options: tuple[str, ...] = ()  # of a selection. One that can't be chosen now is empty
    chosen: int = 0
    says: str = ""  # what an info holds

    @property
    def value(self) -> str:
        if self.kind != SELECTION:
            return self.says
        return self.options[self.chosen] if self.chosen < len(self.options) else "?"

    def place(self, option: str) -> int:
        """Where an option stands. Some have a remark behind them: 250Hz(-108dBm)."""
        for place, offered in enumerate(self.options):
            if offered.split("(")[0].strip() == option:
                return place
        raise ValueError(f"{self.name} can't be {option} on this module, only {self.offers}")

    @property
    def offers(self) -> str:
        return ", ".join(filter(None, self.options))


def _text(data: bytes) -> tuple[str, bytes]:
    """The text that data begins with, and what follows it."""
    text, _, rest = data.partition(b"\0")
    return text.decode("utf-8", "replace"), rest


def device(told: bytes) -> Device:
    name, rest = _text(told)
    if len(rest) < 13:
        raise ValueError("the module says less about itself than ExpressLRS does")
    return Device(name, ".".join(map(str, rest[9:12])), rest[12])


def parameter(number: int, told: bytes) -> Parameter:
    kind = told[1] & 0x3F  # the other bits say whether to hide it
    name, rest = _text(told[2:])
    if kind == SELECTION:
        options, rest = _text(rest)
        return Parameter(number, kind, name, tuple(options.split(";")), rest[0])
    return Parameter(number, kind, name, says=_text(rest)[0] if kind == INFO else "")


class Module:
    """An ExpressLRS module on a serial port, as its menu on a handheld radio sees it."""

    def __init__(self, port: Port) -> None:
        self._port, self._reader = port, crsf.Reader()

    def _heard(self) -> Iterator[tuple[int, bytes]]:
        yield from self._reader.feed(self._port.read(self._port.in_waiting))

    def _send(self, kind: int, data: bytes = b"\0\0", to: int = crsf.TO_MODULE) -> None:
        payload = bytes((to, crsf.HANDSET)) + data
        self._port.write(crsf.frame(kind, payload, crsf.TO_MODULE))

    def _ask(self, kind: int, answer: int, begins: bytes, data: bytes, to: int) -> bytes:
        """What the answer says after its addresses, which must begin like this."""
        gives_up = time.monotonic() + PATIENCE_S
        while time.monotonic() < gives_up:
            self._send(kind, data, to)
            again = time.monotonic() + ASK_AGAIN_S
            while time.monotonic() < again:
                for found, payload in self._heard():
                    if found == answer and payload[1:2] == bytes((to,)):
                        said = payload[2:]
                        if said.startswith(begins):
                            return said
                time.sleep(0.001)
        raise TimeoutError("no answer")

    def device(self, which: int = crsf.TO_MODULE) -> Device:
        """The module, or the drone's receiver while the two are connected."""
        return device(self._ask(crsf.PING, crsf.DEVICE, b"", b"\0\0", which))

    def parameter(self, number: int) -> Parameter:
        """It comes in pieces, each of which says how many are left."""
        for _ in self._heard():
            pass  # late answers to what was asked before
        whole, piece, left = b"", 0, 1
        while left:
            asked = bytes((number, piece))
            said = self._ask(crsf.READ, crsf.PARAMETER, asked[:1], asked, crsf.TO_MODULE)
            if piece and said[1] != left - 1:
                continue  # an older piece that was asked for twice
            left, whole, piece = said[1], whole + said[2:], piece + 1
        return parameter(number, whole)

    def parameters(self) -> list[Parameter]:
        return [self.parameter(i + 1) for i in range(self.device().parameters)]

    def set(self, wanted: Parameter, option: str) -> Parameter:
        """Raises a ValueError if it doesn't take it."""
        place = wanted.place(option)
        if place == wanted.chosen:
            return wanted
        self._send(crsf.WRITE, bytes((wanted.number, place)))
        time.sleep(SETTLED_S)
        now = self.parameter(wanted.number)
        if now.chosen != place:
            raise ValueError(f"{wanted.name} stays {now.value} and doesn't become {option}")
        return now

    def click(self, command: Parameter) -> None:
        self._send(crsf.WRITE, bytes((command.number, CLICK)))

    def link(self, within_s: float) -> crsf.Link | None:
        """How well a drone hears it, once one does. It only says so while one is connected."""
        gives_up, asks = time.monotonic() + within_s, 0.0
        while (now := time.monotonic()) < gives_up:
            if now > asks:  # after a second without a word from us it hangs up
                self._send(crsf.PING)
                asks = now + ASK_AGAIN_S
            for kind, payload in self._heard():
                said = crsf.telemetry(kind, payload)
                if isinstance(said, crsf.Link) and said.quality > 0:
                    return said
            time.sleep(0.001)
        return None


def named(parameters: list[Parameter], name: str) -> Parameter:
    for found in parameters:
        if found.name == name:
            return found
    raise ValueError(f"this module has nothing called {name}")


def shown(parameters: list[Parameter]) -> str:
    lines = [
        f"  {found.name}: {found.value}" for found in parameters if found.kind in (SELECTION, INFO)
    ]
    return "\n".join(lines)


def prepare(module: Module, parameters: list[Parameter]) -> Iterator[str]:
    """Sets what flights need, and says what it changed."""
    for name, option in FOR_FLIGHTS:
        before = named(parameters, name)
        after = module.set(before, option)
        changed = "as it was" if after == before else f"was {before.value}"
        yield f"  {name}: {after.value} ({changed})"


def pair(module: Module, parameters: list[Parameter]) -> crsf.Link:
    """Calls for a drone that waits to be paired, until one is connected."""
    bind, gives_up = named(parameters, "Bind"), time.monotonic() + PAIRING_S
    while time.monotonic() < gives_up:
        module.click(bind)
        if link := module.link(PAIR_AGAIN_S):
            return link
    raise TimeoutError("no drone answered")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", type=Path, required=True, help="see real.example.toml")
    parser.add_argument("--prepare", action="store_true", help="set what flights need")
    parser.add_argument("--pair", action="store_true", help="pair it with a drone that waits")
    args = parser.parse_args()
    try:
        setup = Setup.read(args.setup)
        with closing(open_port(setup.port, setup.baud)) as port:
            module = Module(port)
            try:
                known = module.device()
            except TimeoutError:
                sys.exit(
                    "The module doesn't answer. Unplug it, plug it in and start this within a "
                    "minute: after that it opens its Wi-Fi and stops listening. If it still "
                    "doesn't, look at its CRSF pins: see the README."
                )
            print(f"{known.name}, ExpressLRS {known.version}")
            parameters = module.parameters()
            if args.prepare:
                print("\n".join(prepare(module, parameters)))
            else:
                print(shown(parameters))
            if args.pair:
                print("Calling for the drone. Its battery goes in, out, in, out and in.")
                print(f"Connected: {pair(module, parameters).quality} % of the packets arrive")
                receiver = module.device(crsf.RECEIVER)
                print(f"The drone has {receiver.name}, ExpressLRS {receiver.version}")
    except (OSError, ValueError, struct.error) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
