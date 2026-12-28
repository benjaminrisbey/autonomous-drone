import pytest

from air65.hardware import crsf, module
from air65.hardware.module import COMMAND, FOLDER, INFO, SELECTION, Module

HEARS_AFTER = 2  # clicks on Bind until the made-up drone answers
PIECE = 6  # bytes of a parameter in one frame, as the real one sends at 115200 baud


class MadeUp:
    """A serial port with a module behind it that answers as ExpressLRS 3.6.3 does."""

    def __init__(self, deaf_to: int = 0, stubborn: str = "") -> None:
        self.menu: list[tuple[int, int, str, str, int]] = [
            (0, SELECTION, "Packet Rate", "50Hz(-115dBm);100Hz Full(-112dBm);;250Hz(-108dBm)", 0),
            (0, SELECTION, "Telem Ratio", "Std;Off;1:128;1:64;1:32;1:16;1:8;1:4;1:2;Race", 0),
            (0, SELECTION, "Switch Mode", "Wide;Hybrid", 1),
            (0, SELECTION, "Model Match", "Off;On", 0),
            (0, FOLDER, "TX Power (100)", "\5\6", 0),
            (5, SELECTION, "Max Power", "10;25;50;100;250;500;1000", 3),
            (5, SELECTION, "Dynamic", "Off;Dyn;AUX9", 1),
            (0, COMMAND, "Bind", "", 0),
            (0, INFO, "3.6.3 ISM2G4", "288efe", 0),
        ]
        self.clicks, self.deaf_to, self.stubborn = 0, deaf_to, stubborn
        self.set: list[str] = []
        self._reader, self._out = crsf.Reader(), bytearray()

    @property
    def in_waiting(self) -> int:
        return len(self._out)

    def read(self, size: int, /) -> bytes:
        said = bytes(self._out[:size])
        del self._out[:size]
        return said

    def _say(self, kind: int, data: bytes, who: int = crsf.TO_MODULE) -> None:
        self._out += crsf.frame(kind, bytes((crsf.HANDSET, who)) + data, crsf.HANDSET)

    def _whole(self, number: int) -> bytes:
        parent, kind, name, holds, chosen = self.menu[number - 1]
        begins = bytes((parent, kind)) + name.encode() + b"\0"
        if kind == SELECTION:
            most = holds.count(";")
            return begins + holds.encode() + bytes((0, chosen, 0, most, 0)) + b"mW\0"
        if kind == COMMAND:
            return begins + b"\0\xc8\0"
        return begins + holds.encode() + b"\0"

    def write(self, data: bytes, /) -> int:
        for kind, payload in self._reader.feed(data):
            if self.deaf_to:
                self.deaf_to -= 1
                continue
            to, first, second = payload[0], payload[2], payload[3]
            assert payload[1] == crsf.HANDSET
            if kind == crsf.PING:
                version = bytes((0, 3, 6, 3) if to == crsf.TO_MODULE else (0, 3, 5, 6))
                about = b"RM Ranger\0ELRS" + bytes(4) + version + bytes((len(self.menu), 0))
                self._say(crsf.DEVICE, about, to)
                if self.clicks >= HEARS_AFTER:
                    self._out += crsf.frame(crsf.LINK, bytes((40, 0, 99, 9, 0, 5, 0, 30, 99, 9)))
            elif kind == crsf.READ:
                whole = self._whole(first)
                pieces = [whole[i : i + PIECE] for i in range(0, len(whole), PIECE)]
                left = len(pieces) - second - 1
                self._say(crsf.PARAMETER, bytes((first, left)) + pieces[second])
            elif kind == crsf.WRITE:
                parent, what, name, holds, _ = self.menu[first - 1]
                self.set.append(name)
                if what == COMMAND:
                    self.clicks += 1
                elif name != self.stubborn:
                    self.menu[first - 1] = (parent, what, name, holds, second)
        return len(data)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(module, "SETTLED_S", 0.0)
    monkeypatch.setattr(module, "ASK_AGAIN_S", 0.01)
    monkeypatch.setattr(module, "PATIENCE_S", 0.3)
    monkeypatch.setattr(module, "PAIR_AGAIN_S", 0.05)
    monkeypatch.setattr(module, "PAIRING_S", 0.5)


def test_it_reads_what_the_module_is_and_how_it_is_set():
    line = Module(MadeUp())
    assert line.device() == module.Device("RM Ranger", "3.6.3", 9)
    assert line.device(crsf.RECEIVER).version == "3.5.6"
    told = {found.name: found.value for found in line.parameters()}
    assert told["Packet Rate"] == "50Hz(-115dBm)"
    assert told["Max Power"] == "100"
    assert told["3.6.3 ISM2G4"] == "288efe"


def test_answers_that_get_lost_are_asked_for_again():
    assert Module(MadeUp(deaf_to=3)).device().version == "3.6.3"


def test_a_module_that_says_nothing_is_given_up():
    with pytest.raises(TimeoutError):
        Module(MadeUp(deaf_to=1000)).device()


def test_it_is_set_for_flights_with_the_power_first():
    port = MadeUp()
    line = Module(port)
    said = list(module.prepare(line, line.parameters()))
    told = {found.name: found.value for found in line.parameters()}
    for name, option in module.FOR_FLIGHTS:
        assert told[name].startswith(option)
    assert port.set[0] == "Max Power"
    assert "Model Match" not in port.set  # it was right already
    assert "  Max Power: 10 (was 100)" in said


def test_a_setting_that_it_doesnt_take_is_noticed():
    line = Module(MadeUp(stubborn="Telem Ratio"))
    with pytest.raises(ValueError, match="Telem Ratio stays Std"):
        list(module.prepare(line, line.parameters()))


def test_an_option_that_it_lacks_is_refused():
    line = Module(MadeUp())
    rate = module.named(line.parameters(), "Packet Rate")
    with pytest.raises(ValueError, match="can't be 500Hz"):
        line.set(rate, "500Hz")


def test_it_calls_until_a_drone_answers():
    port = MadeUp()
    line = Module(port)
    assert module.pair(line, line.parameters()) == crsf.Link(99, -40)
    assert port.clicks == HEARS_AFTER


def test_it_gives_up_if_no_drone_answers(monkeypatch):
    monkeypatch.setattr(module, "PAIRING_S", 0.1)
    port = MadeUp()
    port.clicks = -1000
    line = Module(port)
    with pytest.raises(TimeoutError, match="no drone"):
        module.pair(line, line.parameters())
