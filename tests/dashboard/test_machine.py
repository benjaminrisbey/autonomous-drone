"""What the machine is doing, and which trainings are running on it."""

import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pytest

from air65.dashboard import machine
from air65.dashboard.machine import Card, Machine, Seen, Training
from air65.dashboard.past import Went
from shared import there

CARD = Card(
    "NVIDIA GeForce RTX 4090", busy=0.97, used_mb=12000, total_mb=24564, heat_c=61, watts=310
)
FEW = "97, 12000, 24564, 61, 310.52, NVIDIA GeForce RTX 4090"  # what every driver says of a card
OFF = ["Not Active"] * 4  # what a newer one says of each thing that may hold it back
MORE = "450.00, 55, 16, 2730, 3105, {}, {}, {}, {}"  # and of the rest
BOOT = 1798000000.0  # when the stand-in machine started, in seconds since 1970
TRAINING = Training(238038, BOOT, None, None)
TRAIN = ["python", "-u", "-m", "air65.train_circuit", "--out", "runs/wild1.pt"]


class Room(NamedTuple):
    """How full a disk is, as shutil.disk_usage() tells it."""

    total: float
    used: float
    free: float


def looks(seen: Seen) -> dict[str, tuple[str, str]]:
    """What each chip says, and its colour."""
    return {chip["name"]: (chip["value"], chip["look"]) for chip in machine.chips(seen)}


def stand_in_proc(folder: Path) -> Path:
    """A folder that says what /proc does of a machine on which nothing runs yet."""
    folder.mkdir()
    told = f"cpu  10 0 10 80 0 0 0 0 0 0\nbtime {BOOT:.0f}\n"
    (folder / "stat").write_text(told, encoding="utf-8")
    for other in ("self", "sys"):
        (folder / other).mkdir()
    return folder


def running(
    proc: Path, pid: int, command: list[str], after_s: float, cwd: Path, prints: Path
) -> None:
    """A program in the stand-in /proc that began `after_s` after the machine started, in the
    folder `cwd`, and prints into `prints`."""
    folder = proc / str(pid)
    (folder / "fd").mkdir(parents=True)
    (folder / "cmdline").write_bytes("\0".join(command).encode() + b"\0")
    # After its name, which may hold anything, the 20th number is when it began, in clock ticks.
    ticks = int(after_s * os.sysconf("SC_CLK_TCK"))
    before = " ".join(["0"] * 18)
    (folder / "stat").write_text(
        f"{pid} (python) (3.12) S {before} {ticks} 0 0\n", encoding="utf-8"
    )
    (folder / "cwd").symlink_to(cwd)
    (folder / "fd" / "1").symlink_to(prints)


def test_what_the_card_says_of_itself_is_read():
    card = machine.read_card(FEW)
    assert card == Card("NVIDIA GeForce RTX 4090", 0.97, 12000.0, 24564.0, 61.0, 310.52)
    assert card.full == pytest.approx(12000 / 24564)
    assert there(machine.read_card("3, 300, 8192, 40, [N/A], GeForce GTX 1070")).watts is None
    assert machine.read_card("No devices were found") is None
    assert machine.read_card("") is None


def test_what_a_newer_driver_says_besides_is_read():
    card = there(machine.read_card(f"{FEW}, {MORE.format(*OFF)}"))
    assert (card.most_watts, card.fans, card.to_spare_c) == (450.0, 0.55, 16.0)
    assert (card.mhz, card.most_mhz, card.held_by) == (2730.0, 3105.0, "")
    for i, held_by in enumerate(("heat", "heat", "power", "power")):
        on = [*OFF[:i], "Active", *OFF[i + 1 :]]
        assert there(machine.read_card(f"{FEW}, {MORE.format(*on)}")).held_by == held_by
    # A card that has nothing to say of all that is as one that was not asked.
    silent = ", ".join([FEW, *["[N/A]"] * len(machine.CARD_MORE)])
    assert machine.read_card(silent) == machine.read_card(FEW)


@pytest.mark.parametrize("newer", [True, False])
def test_an_older_driver_is_asked_again_for_what_it_knows(tmp_path, monkeypatch, newer):
    says = f'echo "{FEW}, {MORE.format(*OFF)}"; exit' if newer else "echo No such field; exit 2"
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f'#!/bin/sh\ncase "$1" in *fan.speed*) {says};; esac\necho "{FEW}"\n')
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    card = there(machine.card())
    assert (card.name, card.watts) == ("NVIDIA GeForce RTX 4090", 310.52)
    assert card.fans == (0.55 if newer else None)


def test_the_memory_is_told_with_what_had_no_room_in_it(tmp_path):
    kept = {"MemTotal": 48, "MemFree": 1, "MemAvailable": 28, "SwapTotal": 16, "SwapFree": 14.5}
    lines = [f"{name}:       {gb * 1e6:.0f} kB\n" for name, gb in kept.items()]
    (tmp_path / "meminfo").write_text("".join(lines), encoding="utf-8")
    assert machine.memory(tmp_path) == ((20.0, 48.0), (1.5, 16.0))


def test_a_linux_inside_windows_has_no_more_room_than_windows(tmp_path, monkeypatch):
    windows, version = tmp_path / "c", tmp_path / "version"
    windows.mkdir()
    rooms = {tmp_path: Room(1000e9, 10e9, 990e9), windows: Room(950e9, 150e9, 800e9)}
    monkeypatch.setattr(machine.shutil, "disk_usage", rooms.__getitem__)
    version.write_text("Linux version 6.6.87.2-microsoft-standard-WSL2", encoding="utf-8")
    assert machine.disk(tmp_path, windows, tmp_path) == (800.0, 950.0)
    rooms[windows] = Room(4000e9, 1000e9, 3000e9)  # there is room enough outside
    assert machine.disk(tmp_path, windows, tmp_path) == (990.0, 1000.0)
    version.write_text("Linux version 6.8.0-31-generic", encoding="utf-8")
    rooms[windows] = Room(950e9, 150e9, 800e9)
    assert machine.disk(tmp_path, windows, tmp_path) == (990.0, 1000.0)


@pytest.mark.parametrize(
    "command",
    [
        ["/home/me/drone/.venv/bin/python", "-u", "-m", "air65.train_circuit", "--out", "a.pt"],
        ["python", "-m", "air65.training.train_circuit", "--out", "a.pt", "--circuits", "track1"],
        ["python", "-m", "air65.training.train_joints", "--out", "d.pt"],
        ["python", "-m", "air65", "train-joints", "--out", "d.pt"],
        ["/home/me/drone/.venv/bin/air65", "train-circuit", "--out", "a.pt"],
        ["/usr/bin/python3", "/home/me/drone/.venv/bin/air65", "train-circuit", "--out", "a.pt"],
    ],
)
def test_a_training_is_known_however_it_was_started(command):
    assert machine.is_training(command)


@pytest.mark.parametrize(
    "command",
    [
        ["python", "-m", "air65", "dashboard", "--runs", "runs"],
        ["python", "-m", "air65", "fly-again", "runs/train1.pt", "track1", "out.json"],
        ["python", "-m", "air65.trials.racers", "runs/train1.pt"],
        ["/home/me/air65.train/.venv/bin/python", "train.py", "--out", "a.pt"],
        ["python", "-m", "air65"],
        [],
    ],
)
def test_another_program_is_no_training(command):
    assert not machine.is_training(command)


def test_the_trainings_running_are_found_with_where_they_write(tmp_path):
    proc, checkout = stand_in_proc(tmp_path / "proc"), tmp_path / "drone"
    log = checkout / "runs" / "wild1.log"
    log.parent.mkdir(parents=True)
    log.write_text("", encoding="utf-8")
    running(proc, 4242, TRAIN, 250.0, checkout, log)
    running(proc, 4243, [*TRAIN[:-1], "runs/wild2.pt"], 250.5, checkout, Path("/dev/null"))
    running(proc, 77, ["python", "-m", "air65", "dashboard"], 300.0, checkout, log)
    running(proc, 78, ["python", "-m", "air65.train_circuit", "--help"], 300.0, checkout, log)
    running(proc, 79, [*TRAIN, "--test", "a.pt"], 300.0, checkout, log)
    running(proc, 4244, [*TRAIN[:-2], "--out=runs/wild3.pt"], 251.0, checkout, log)
    running(proc, 4245, TRAIN[:-2], 251.5, checkout, log)  # to where it saves by itself
    (proc / "80").mkdir()  # a program that ended while this looked

    found = sorted(machine.trainings(proc), key=lambda training: training.pid)
    assert found == [
        Training(4242, BOOT + 250.0, log, checkout / "runs" / "wild1.pt"),
        Training(4243, BOOT + 250.5, None, checkout / "runs" / "wild2.pt"),  # into no file
        Training(4244, BOOT + 251.0, log, checkout / "runs" / "wild3.pt"),
        Training(4245, BOOT + 251.5, log, None),
    ]


def test_each_number_of_the_machine_has_its_colour():
    well = Seen(card=CARD, processor=0.4, memory_gb=(20.0, 48.0), disk_gb=(800.0, 1000.0))
    well = replace(well, trainings=[TRAINING])
    assert looks(well) == {
        "Card": ("97 % busy", "g"),
        "Card memory": ("49 % full", "g"),
        "Card heat": ("61 °C", "g"),
        "Processor": ("40 % busy", "g"),
        "Memory": ("42 % full", "g"),
        "Disk": ("800 GB free", "g"),
    }
    held_up = replace(well, card=replace(CARD, busy=0.3))
    assert looks(held_up)["Card"] == ("30 % busy", "y")  # a training is waiting for something
    assert looks(replace(held_up, trainings=[]))["Card"] == ("30 % busy", "n")


@pytest.mark.parametrize(
    ("chip", "seen", "look"),
    [
        ("Card memory", Seen(card=replace(CARD, used_mb=22000)), "y"),
        ("Card memory", Seen(card=replace(CARD, used_mb=24000)), "r"),
        ("Card heat", Seen(card=replace(CARD, heat_c=82)), "y"),
        ("Card heat", Seen(card=replace(CARD, heat_c=88)), "r"),
        ("Card heat", Seen(card=replace(CARD, held_by="heat")), "y"),  # one made to stay cooler
        ("Card heat", Seen(card=replace(CARD, heat_c=88, held_by="heat")), "r"),
        ("Processor", Seen(processor=1.0), "y"),  # a busy processor is never wrong
        ("Memory", Seen(memory_gb=(44.0, 48.0)), "y"),
        ("Memory", Seen(memory_gb=(47.0, 48.0)), "r"),
        ("Disk", Seen(disk_gb=(20.0, 1000.0)), "y"),
        ("Disk", Seen(disk_gb=(3.0, 1000.0)), "r"),
    ],
)
def test_a_number_that_is_worth_a_look_or_wrong_is_coloured(chip, seen, look):
    assert looks(seen)[chip][1] == look


def test_what_is_not_known_of_the_machine_is_left_out():
    assert looks(Seen()) == {"Card": ("not found", "n"), "Disk": ("0 GB free", "r")}


def test_the_card_is_at_work_whatever_uses_it_and_through_short_pauses():
    def seen(busy: float, *minutes: float | None) -> Seen:
        went = {"Card": Went(list(minutes), BOOT, 1.0, BOOT, BOOT)} if minutes else {}
        return Seen(card=replace(CARD, busy=busy), went=went)

    assert machine.at_work(seen(0.98))  # with no training known, such as during a test
    assert machine.at_work(seen(0.0, 0.0, 0.9, 0.1))  # it was busy a minute ago
    assert not machine.at_work(seen(0.1, 0.9, 0.1, 0.1))
    assert not machine.at_work(seen(0.1, None))
    assert not machine.at_work(Seen())


def test_the_machine_in_words():
    seen = Seen(card=CARD, threads=48, memory_gb=(20.4, 48.0), own=0.012)
    assert machine.rows(seen) == [
        {"name": "Graphics card", "value": "NVIDIA GeForce RTX 4090, drawing 310 W"},
        {"name": "Its memory", "value": "11.7 of 24.0 GB in use"},
        {"name": "Processor", "value": "48 threads"},
        {"name": "Memory", "value": "20 of 48 GB in use"},
        {"name": "This page costs", "value": "1.2 % of one processor thread, none of the card"},
    ]
    silent = replace(seen, card=replace(CARD, watts=None), own=None)
    assert machine.rows(silent)[0]["value"] == "NVIDIA GeForce RTX 4090"
    assert [row["name"] for row in machine.rows(Seen(threads=4))] == ["Processor", "Memory"]


@pytest.mark.skipif(not (machine.PROC / "stat").exists(), reason="needs Linux's /proc")
def test_a_look_at_this_machine(tmp_path):
    here = Machine(disk=tmp_path)
    first, second = here.look(), here.look()
    assert (first.processor, first.own) == (None, None)  # shares are of the time between two looks
    assert 0.0 <= there(second.processor) <= 1.0
    assert there(second.own) >= 0.0
    assert second.threads >= 1
    assert 0.0 < second.memory_gb[0] < second.memory_gb[1]
    assert 0.0 < second.disk_gb[0] <= second.disk_gb[1]
    assert set(second.went) >= {"Memory", "Processor"}
    assert second.went["Memory"].highest >= max(first.memory_gb[0], second.memory_gb[0])
    assert here.seen is second


@pytest.mark.skipif(not (machine.PROC / "stat").exists(), reason="needs Linux's /proc")
def test_it_keeps_looking_until_it_is_stopped(tmp_path, monkeypatch, until):
    monkeypatch.setattr(machine, "card", lambda: None)  # so that a look takes no time
    here = Machine(disk=tmp_path, every_s=0.01)
    here.start()
    first = here.seen
    until(lambda: here.seen is not first, "a second look")
    here.stop()
    until(
        lambda: all(thread.name != "machine" for thread in threading.enumerate()),
        "its looking to end",
    )


def test_a_look_that_fails_isnt_the_last(tmp_path, monkeypatch, capsys):
    looked = threading.Event()
    looking, looks = Machine(tmp_path, every_s=0.01), []

    def look() -> None:
        looks.append(len(looks))
        if len(looks) == 2:
            raise FileNotFoundError("the folder is away")
        if len(looks) == 3:
            looked.set()

    monkeypatch.setattr(looking, "look", look)
    looking.start()
    try:
        assert looked.wait(5.0)
    finally:
        looking.stop()
    assert "the folder is away" in capsys.readouterr().err
