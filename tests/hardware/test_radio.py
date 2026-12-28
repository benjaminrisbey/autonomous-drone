"""Sending sticks to a real drone, with a radio module and flight controller that stand in at the
other end of a serial line."""

import contextlib
import math
import os
import random
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

import clogged
from air65.hardware import betaflight, crsf, radio
from air65.hardware.betaflight import ARM, CENTRED, MODE, PITCH, ROLL, THROTTLE, YAW
from air65.hardware.radio import (
    ARMING_S,
    GOODBYE_S,
    SAFE_S,
    STALE_S,
    Heard,
    Order,
    Phase,
    Radio,
    StoppedByHandError,
    Transmitter,
)

STICKS = (0.25, -0.5, 1.0, 0.4)


def test_the_checksum_is_the_published_one():
    assert crsf.crc8(b"123456789") == 0xBC  # CRC-8/DVB-S2's check value


def test_centred_channels_are_the_usual_bytes():
    sent = crsf.channels_frame([992] * 16)
    assert sent[:3] == bytes((0xEE, 24, 0x16))
    assert sent[3:14] == bytes((0xE0, 0x03, 0x1F, 0xF8, 0xC0, 0x07, 0x3E, 0xF0, 0x81, 0x0F, 0x7C))
    assert len(sent) == 26


def test_channels_survive_the_trip():
    values = [random.Random(i).randrange(2048) for i in range(16)]
    [(kind, payload)] = crsf.Reader().feed(crsf.channels_frame(values))
    assert kind == crsf.CHANNELS
    assert crsf.channels_in(payload) == values


def test_channel_values_and_pulse_lengths():
    assert [crsf.channel(us) for us in (0, 988, 1500, 2012, 3000)] == [172, 172, 992, 1811, 1811]
    for us in range(1000, 2001):
        assert abs(crsf.microseconds(crsf.channel(us)) - us) <= 0.7


def test_the_reader_finds_frames_among_rubbish():
    battery = crsf.frame(crsf.BATTERY, struct.pack(">HH", 41, 0) + bytes(4))
    mode = crsf.frame(crsf.FLIGHT_MODE, b"AIR*\0")
    hurt = bytearray(battery)
    hurt[4] ^= 0x10
    stream = b"\x01\xc8\x05" + battery + bytes(hurt) + mode + b"\xc8" + battery
    for size in (1, 7, len(stream)):
        reader = crsf.Reader()
        got = [
            crsf.telemetry(*found)
            for i in range(0, len(stream), size)
            for found in reader.feed(stream[i : i + size])
        ]
        assert got == [crsf.Battery(4.1), crsf.FlightMode("AIR", False), crsf.Battery(4.1)]
        assert reader.damaged >= 1


def test_the_reader_survives_noise():
    noise = random.Random(1).randbytes(20000)
    reader = crsf.Reader()
    for i in range(0, len(noise), 13):
        for kind, payload in reader.feed(noise[i : i + 13]):
            crsf.telemetry(kind, payload)
    assert len(reader._waiting) <= crsf.MOST_BYTES  # noqa: SLF001


def test_what_telemetry_says():
    link = bytes((60, 55, 98, 10, 0, 5, 3, 50, 100, 8))
    assert crsf.telemetry(crsf.LINK, link) == crsf.Link(98, -55)
    pitch, roll = 0.3, 0.4
    level = crsf.telemetry(crsf.ATTITUDE, struct.pack(">hhh", 3000, 4000, -20000))
    assert isinstance(level, crsf.Attitude)
    assert level.tilt == pytest.approx(math.acos(math.cos(pitch) * math.cos(roll)))
    assert crsf.telemetry(crsf.FLIGHT_MODE, b"!FS!\0") == crsf.FlightMode("!FS!", True)
    assert crsf.telemetry(crsf.FLIGHT_MODE, b"STAB*\0") == crsf.FlightMode("STAB", False)
    assert crsf.telemetry(crsf.BATTERY, b"") is None
    assert crsf.telemetry(0x02, bytes(15)) is None


def test_sticks_go_where_betaflight_expects_them():
    us = [crsf.microseconds(v) for v in betaflight.channels(STICKS, armed=True)]
    wanted = {ROLL: 1625, PITCH: 1250, YAW: 2000, THROTTLE: 1430, ARM: 2000, MODE: 2000}
    for place, pulse in wanted.items():
        assert us[place] == pytest.approx(pulse, abs=0.7)


def test_sticks_that_are_no_numbers_are_never_sent():
    with pytest.raises(ValueError, match="no sticks"):
        betaflight.channels((0.0, 0.0, 0.0, math.nan), armed=True)


def test_betaflight_arms_only_as_it_should():
    drone = betaflight.Receiver()
    drone.take(betaflight.channels(CENTRED, armed=True))
    assert not drone.armed  # it never saw the switch off
    drone.take(betaflight.channels(CENTRED, armed=False))
    drone.take(betaflight.channels(STICKS, armed=True))
    drone.take(betaflight.channels(CENTRED, armed=True))
    assert not drone.armed  # the throttle was up
    drone.take(betaflight.channels(CENTRED, armed=False))
    drone.take(betaflight.channels(CENTRED, armed=True))
    drone.take(betaflight.channels(STICKS, armed=True))
    assert drone.armed
    assert drone.mode == "AIR"
    assert drone.sticks == pytest.approx(STICKS, abs=0.002)
    drone.take(betaflight.channels(STICKS, armed=False))
    assert drone.mode == "AIR*"


def is_on(values: list[int]) -> bool:
    return crsf.microseconds(values[ARM]) > betaflight.ON_US


def flying(at: float = 10.0) -> Transmitter:
    sender = Transmitter(0.0)
    for i in range(round(at / 0.01) + 1):
        now = i * 0.01
        sender.channels(now, Order(now, fly=True, sticks=STICKS))
    assert sender.phase is Phase.FLYING
    return sender


def test_the_transmitter_shows_the_switch_off_then_on_before_the_throttle_moves():
    sender, seen = Transmitter(0.0), []
    for i in range(200):
        now = i * 0.01
        values = sender.channels(now, Order(now, fly=True, sticks=STICKS))
        seen.append((now, is_on(values), crsf.microseconds(values[THROTTLE]) > 1050))
    on = next(now for now, armed, _ in seen if armed)
    up = next(now for now, _, throttle in seen if throttle)
    assert on == pytest.approx(SAFE_S, abs=0.02)
    assert up - on == pytest.approx(ARMING_S, abs=0.02)


def test_the_motors_stay_off_until_asked():
    sender = Transmitter(0.0)
    assert not any(is_on(sender.channels(i * 0.01, Order(i * 0.01))) for i in range(500))
    assert sender.phase is Phase.SAFE


@pytest.mark.parametrize(
    "order",
    [
        Order(10.0, fly=True, stop=True, sticks=STICKS),
        Order(10.0, fly=False, sticks=STICKS),
        Order(10.0 - STALE_S - 0.01, fly=True, sticks=STICKS),
        Order(10.0, fly=True, sticks=(0.0, math.nan, 0.0, 0.5)),
        Order(10.0, fly=True, sticks=(0.0, 0.0, 0.0, math.inf)),
    ],
    ids=["asked", "no longer wanted", "stale", "nan", "infinite"],
)
def test_what_stops_the_motors_stops_them_for_good(order):
    sender = flying()
    assert not is_on(sender.channels(10.0, order))
    for i in range(300):
        now = 10.0 + i * 0.01
        assert not is_on(sender.channels(now, Order(now, fly=True, sticks=STICKS)))
    assert sender.phase is Phase.STOPPED


# From here on with a real serial line, or as good as.


def test_sticks_reach_the_drone(module):
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        assert not line.drone.armed
        link.start()
        assert line.drone.armed
        assert line.drone.acro
        for _ in range(30):
            link.send(STICKS)
            time.sleep(0.01)
        assert line.drone.sticks == pytest.approx(STICKS, abs=0.002)
        heard = link.heard()
        assert heard.volts == 4.2
        assert heard.phase is Phase.FLYING
        asked = time.monotonic()
        link.stop()
        assert line.off_after(asked) < 0.1
    times = [at for at, *_ in line.frames]
    assert (len(times) - 1) / (
        times[-1] - times[0]
    ) > 100  # 250 on a machine with nothing else to do


@pytest.mark.skipif(sys.platform != "linux", reason="Linux's own way of setting speeds")
@pytest.mark.parametrize("baud", [115200, 400000, 420000, 460800, 921600])
def test_the_port_gets_the_speed_it_was_asked_for(module, baud):
    import fcntl

    line = module()
    with radio._open(line.port, baud) as port:  # noqa: SLF001
        numbers = fcntl.ioctl(port.fileno(), 0x802C542A, bytes(44))
    assert struct.unpack("4I20B2I", numbers)[-2:] == (baud, baud)


def test_a_pilot_that_hangs_loses_the_motors(module):
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        link.start()
        link.send(STICKS)
        assert line.off_after(time.monotonic()) < STALE_S + 0.15
        for _ in range(20):  # too late
            link.send(STICKS)
            time.sleep(0.01)
        assert not line.drone.armed
        assert link.heard().phase is Phase.STOPPED


def test_a_second_program_cant_have_the_port(module):
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        link.start()
        began = time.monotonic()
        with Radio(line.port, 400000) as second:
            while second.heard().phase is Phase.STARTING and time.monotonic() < began + 5:
                link.send(STICKS)
                time.sleep(0.01)
            assert second.heard().phase is Phase.BROKEN
            for _ in range(20):
                link.send(STICKS)
                time.sleep(0.01)
            assert all(armed for at, armed, _ in list(line.frames) if at > began)


def ended(pid: int, within_s: float) -> bool:
    """Whether a process that isn't ours to wait for is over within this time."""
    end = time.monotonic() + within_s
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)  # sends nothing: it only asks whether the process is there
        except ProcessLookupError:
            return True
        # On Linux it is still there when it is over and nobody has asked after it yet.
        with contextlib.suppress(OSError):
            if Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z":
                return True
        time.sleep(0.01)
    return False


TYPED = {"Ctrl-Z": "SIGTSTP", "Ctrl-\\": "SIGQUIT"}


@pytest.mark.parametrize(
    "end", ["killed", "terminated", "forgets to close it", "radio told to go", *TYPED]
)
def test_a_pilot_that_ends_loses_the_motors(module, end):
    line = module()
    # A shell makes what it starts in the background deaf to Ctrl-\, maybe these tests as well.
    program = (
        "import signal, time\n"
        "from air65.hardware.radio import Radio\n"
        "if __name__ == '__main__':\n"
        "    signal.signal(signal.SIGQUIT, signal.SIG_DFL)\n"
        f"    radio = Radio({line.port!r}, 400000)\n"
        "    radio.open()\n"
        "    radio.start()\n"
        "    print(radio._process.pid, flush=True)\n"
        f"    for _ in range({30 if end == 'forgets to close it' else 1000}):\n"
        "        radio.send((0.0, 0.0, 0.0, 0.5))\n"
        "        time.sleep(0.01)\n"
    )
    # This pilot is killed, and Python would remark on the two locks it then has to clear away.
    quietly = [sys.executable, "-W", "ignore:resource_tracker:UserWarning", "-c", program]
    # What is typed in a terminal goes to every process of the pilot's group.
    with subprocess.Popen(quietly, stdout=subprocess.PIPE, process_group=0) as pilot:
        try:
            assert pilot.stdout is not None
            sender = int(pilot.stdout.readline())
            time.sleep(0.1)
            assert line.drone.armed
            began = time.monotonic()
            if end == "killed":
                pilot.kill()
            elif end == "terminated":
                pilot.terminate()
            elif end == "radio told to go":
                os.kill(sender, signal.SIGTERM)
            elif end in TYPED:
                os.killpg(pilot.pid, getattr(signal, TYPED[end]))
            assert line.off_after(began) < STALE_S + (0.45 if "forgets" in end else 0.15)
        finally:
            pilot.kill()
            with contextlib.suppress(ProcessLookupError):  # all of them may be gone
                os.killpg(pilot.pid, signal.SIGCONT)  # whatever Ctrl-Z has left standing
    # The radio goes on saying "motors off" for GOODBYE_S, then hangs up and is over. Only after
    # that is the module unplugged: a radio whose port breaks says so loudly on its way out.
    assert ended(sender, GOODBYE_S + 2.0)


@pytest.mark.parametrize(
    ("kind", "complaint"),
    [
        ({"answers": False}, "doesn't answer"),
        ({"arms": False}, "didn't start its motors"),
        ({"name": "STAB"}, "acro"),
    ],
)
def test_it_wont_fly_a_drone_that_isnt_ready(module, kind, complaint):
    line = module(**kind)
    with Radio(line.port, 400000) as link:
        link.open()
        with pytest.raises(ConnectionError, match=complaint):
            link.start()
        time.sleep(0.05)
        assert not line.drone.armed


def test_the_motors_can_be_stopped_while_they_start(module):
    line = module(answers=False)  # so that it goes on waiting for the drone's word
    with Radio(line.port, 400000) as link:
        link.open()
        with pytest.raises(StoppedByHandError):
            link.start(lambda: line.drone.armed)
        assert line.off_after(time.monotonic()) < 0.1


def test_a_port_that_gets_stuck_still_hears_motors_off(module):
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        link.start()
        line.deaf = True
        end = time.monotonic() + 5
        while link.heard().phase is Phase.FLYING and time.monotonic() < end:
            link.send(STICKS)
            time.sleep(0.01)
        assert link.heard().phase is Phase.STOPPED
        assert line.drone.armed  # it can't know yet
        line.deaf = False
        assert line.off_after(time.monotonic()) < 0.2


def test_a_port_that_passes_nothing_on_is_noticed_before_it_is_full(module, monkeypatch, tmp_path):
    clogs = tmp_path / "clogs"
    monkeypatch.setenv(clogged.CLOGS, str(clogs))
    monkeypatch.setattr(radio, "_run", clogged.run)
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        link.start()
        clogs.touch()
        began = time.monotonic()
        while link.heard().phase is Phase.FLYING and time.monotonic() < began + 5:
            link.send(STICKS)
            time.sleep(0.01)
        assert time.monotonic() - began < 0.5
        clogs.unlink()
        assert line.off_after(time.monotonic()) < 0.3


def test_it_notices_an_unplugged_module(module):
    line = module()
    with Radio(line.port, 400000) as link:
        link.open()
        line.unplug()
        end = time.monotonic() + 3
        while link.heard().phase is not Phase.BROKEN and time.monotonic() < end:
            time.sleep(0.01)
        assert link.heard().phase is Phase.BROKEN
        with pytest.raises(ConnectionError):
            link.start()


def test_a_port_that_isnt_there(module):  # noqa: ARG001
    with Radio("/dev/no-such-port", 400000) as link:
        with pytest.raises(ConnectionError, match="No such file"):
            link.open()
        assert "/dev/no-such-port" in link.trouble


def test_what_the_drone_said_survives_the_trip_between_the_processes():
    for flags in ((True, False, False, False), (False, True, False, True)):
        said = Heard(Phase.FLYING, 3.9, 1.0, 98.0, 2.0, 0.3, 3.0, *flags, mode_at=4.0)
        assert radio._heard(radio._numbers(said)) == said  # noqa: SLF001


def test_what_the_pilot_asks_survives_it_too():
    for asked in (Order(), Order(12.5, True, False, (0.1, -0.2, 0.3, 0.6))):
        assert radio._order(radio._asked(asked)) == asked  # noqa: SLF001
    # Before the pilot has asked anything, what the sending process reads is an order never given.
    assert radio._asked(Order()) == [-math.inf, 0.0, 0.0, 0.0, 0.0, 0.0]  # noqa: SLF001


def test_each_thing_the_drone_says_is_heard_with_its_time():
    heard = Heard()
    for said in (
        crsf.Battery(3.9),
        crsf.Link(98, -55),
        crsf.Attitude(0.3),
        crsf.FlightMode("AIR", True),
        None,
    ):
        heard = radio.hear(heard, said, 5.0)
    assert heard == Heard(Phase.STARTING, 3.9, 5.0, 98, 5.0, 0.3, 5.0, True, True, mode_at=5.0)
    assert radio.hear(heard, crsf.FlightMode("!FS!", False), 6.0).failsafe


@pytest.mark.parametrize(
    ("said", "name", "armed", "refuses"),
    [
        (b"AIR*\0", "AIR", False, False),
        (b"AIR!\0", "AIR", False, True),
        (b"AIR?\0", "AIR", False, False),
        (b"ANGL!\0", "ANGL", False, True),
        (b"AIR\0", "AIR", True, False),
        (b"!FS!\0", "!FS!", True, False),
        (b"!FS!*\0", "!FS!", False, False),
    ],
)
def test_whether_its_motors_run_or_it_refuses_to_start_them(said, name, armed, refuses):
    mode = crsf.telemetry(crsf.FLIGHT_MODE, said)
    assert mode == crsf.FlightMode(name, armed, refuses)
    heard = radio.hear(Heard(), mode, 5.0)
    assert (heard.armed, heard.refuses, heard.acro) == (armed, refuses, name == "AIR")


def test_nothing_is_known_before_the_drone_speaks():
    heard = Heard()
    assert math.isnan(heard.volts)
    assert heard.volts_at == heard.mode_at == -math.inf
