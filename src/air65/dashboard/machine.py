"""What the machine is doing: its graphics card, processor, memory and disk, and which trainings
are running on it.

The card is only asked for its counters, through nvidia-smi: nothing is computed on it. The rest
is read from /proc, as Linux keeps it.
"""

import os
import shutil
import subprocess
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

from .past import Past, Went
from .words import percent

PROC = Path("/proc")
WINDOWS = Path("/mnt/c")  # where a Linux that runs inside Windows finds the disk of Windows
CARD_ASKED = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,name"
# What a newer driver says besides, in the order that read_card() reads it.
CARD_MORE = (
    "enforced.power.limit",
    "fan.speed",
    "temperature.gpu.tlimit",
    "clocks.sm",
    "clocks.max.sm",
    "clocks_throttle_reasons.sw_thermal_slowdown",
    "clocks_throttle_reasons.hw_thermal_slowdown",
    "clocks_throttle_reasons.sw_power_cap",
    "clocks_throttle_reasons.hw_power_brake_slowdown",
)
EVERY_S = 5.0  # between two looks at the machine


@dataclass(frozen=True)
class Card:
    """A graphics card's counters. What it draws, and all that follows that, not every card or
    driver says."""

    name: str
    busy: float  # the share of the last second that it computed
    used_mb: float
    total_mb: float
    heat_c: float
    watts: float | None
    most_watts: float | None = None  # that it may draw
    fans: float | None = None  # the share of their full speed
    to_spare_c: float | None = None  # how much hotter it may get before it slows itself down
    mhz: float | None = None  # how fast it runs
    most_mhz: float | None = None
    held_by: str | None = None  # what slows it down: "heat", "power", or "" where nothing does

    @property
    def full(self) -> float:
        """The share of its memory that is in use."""
        return self.used_mb / self.total_mb if self.total_mb else 0.0


def _counter(said: str) -> float | None:
    """A counter, or None where the card has none to give: [N/A]."""
    try:
        return float(said)
    except ValueError:
        return None


def read_card(line: str) -> Card | None:
    """One line of nvidia-smi's answer to CARD_ASKED, with CARD_MORE after it or without, or None
    if it is not one."""
    parts = [part.strip() for part in line.split(",")]
    try:
        busy, used, total, heat = (float(part) for part in parts[:4])
        card = Card(parts[5], busy / 100, used, total, heat, _counter(parts[4]))
    except (ValueError, IndexError):
        return None
    more = parts[6:]
    if len(more) != len(CARD_MORE):
        return card
    most_watts, fans, to_spare, mhz, most_mhz = (_counter(said) for said in more[:5])
    by_heat, by_power = more[5:7], more[7:9]  # each "Active" or "Not Active", or [N/A]
    held_by = "heat" if "Active" in by_heat else "power" if "Active" in by_power else ""
    return replace(
        card,
        most_watts=most_watts,
        fans=None if fans is None else fans / 100,
        to_spare_c=to_spare,
        mhz=mhz,
        most_mhz=most_mhz,
        held_by=held_by if held_by or "Not Active" in more else None,
    )


def card() -> Card | None:
    """The first graphics card, or None on a machine without nvidia-smi. An older driver refuses
    a question that holds a counter it does not know, so it is then asked for the few that every
    driver knows."""
    for asked in (",".join((CARD_ASKED, *CARD_MORE)), CARD_ASKED):
        command = ["nvidia-smi", f"--query-gpu={asked}", "--format=csv,noheader,nounits"]
        try:
            answer = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
        except (OSError, subprocess.SubprocessError):
            continue
        return read_card(answer.stdout.split("\n")[0])
    return None


@dataclass(frozen=True)
class Training:
    """A training that is running."""

    pid: int
    began: float  # seconds since 1970
    log: Path | None  # where what it prints goes
    pilot: Path | None  # what it was told to write with --out, if it was told


def is_training(command: list[str]) -> bool:
    """Whether a command line is one of this project's trainings, however it was started: through
    the one command, as `air65 train-circuit ...`, or as a file of the package, as checkouts from
    before there was one command do. Wherever the checkout is, and whatever its files are called:
    only the program and what it was asked to run are looked at."""
    words = [Path(word).name for word in command]
    at = next((i for i, word in enumerate(words) if word.split(".")[0] == "air65"), None)
    if at is None:
        return False
    package, _, file = words[at].rpartition(".")
    asked = file if package else "".join(words[at + 1 : at + 2])  # the file, or the command's name
    return asked.replace("_", "-").startswith("train")


def _told(command: list[str], option: str) -> str | None:
    """What a command line gives an option, as `--out X` or as `--out=X`, or None."""
    for word, after in zip(command, [*command[1:], ""], strict=True):
        if word == option:
            return after or None
        if word.startswith(f"{option}="):
            return word.removeprefix(f"{option}=")
    return None


def _boot(proc: Path) -> float:
    for line in (proc / "stat").read_text().splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    raise OSError(f"{proc / 'stat'} does not say when the machine started")


def trainings(proc: Path = PROC) -> list[Training]:
    """The trainings running now, found by their command lines. One that started or ended while
    this looked is left out."""
    found = []
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            command = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")[:-1]
            if not is_training(command) or {"--help", "-h", "--test"} & set(command):
                continue
            ticks = float((folder / "stat").read_text().rpartition(")")[2].split()[19])
            began = _boot(proc) + ticks / os.sysconf("SC_CLK_TCK")
            out = _told(command, "--out")
            pilot = (folder / "cwd").readlink() / out if out else None
            printed = (folder / "fd" / "1").readlink()
        except (OSError, ValueError, IndexError):
            continue
        log = printed if printed.is_file() else None  # not a terminal or a pipe
        found.append(Training(int(folder.name), began, log, pilot))
    return found


def _ticks() -> tuple[float, float]:
    """The processor's time so far, all threads together: busy, and in all."""
    counted = [float(word) for word in (PROC / "stat").read_text().split("\n")[0].split()[1:]]
    idle = counted[3] + counted[4]  # idle, and waiting for a disk
    return sum(counted) - idle, sum(counted)


def memory(proc: Path = PROC) -> tuple[tuple[float, float], tuple[float, float]]:
    """The machine's memory in GB, in use and in all. And after it the same of its swap: the part
    of the disk that takes what the memory has no room for."""
    told = dict(line.split(":") for line in (proc / "meminfo").read_text().splitlines())
    names = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    total, free, swap, swap_free = (float(told[name].split()[0]) / 1e6 for name in names)
    return (total - free, total), (swap - swap_free, swap)


def disk(folder: Path, windows: Path = WINDOWS, proc: Path = PROC) -> tuple[float, float]:
    """The room on the disk of that folder in GB: free, and in all. The disk of a Linux that runs
    inside Windows is a file on the disk of Windows, and says how large that file may grow. There
    is no more room than Windows itself has left, so where that is less, it is what is told."""
    room = shutil.disk_usage(folder)
    kernel = (proc / "version").read_text().lower()
    if "microsoft" in kernel and windows.is_dir():
        room = min(room, shutil.disk_usage(windows), key=lambda usage: usage.free)
    return room.free / 1e9, room.total / 1e9


@dataclass
class Seen:
    """The machine at one moment."""

    at: float = 0.0
    card: Card | None = None
    processor: float | None = None  # the share of all its threads that were busy
    threads: int = 0
    memory_gb: tuple[float, float] = (0.0, 0.0)  # in use, and in all
    swap_gb: tuple[float, float] = (0.0, 0.0)  # in use, and in all
    disk_gb: tuple[float, float] = (0.0, 0.0)  # free, and in all
    trainings: list[Training] = field(default_factory=list)
    own: float | None = None  # the share of one thread that this program used
    went: dict[str, Went] = field(default_factory=dict)  # how its numbers went, by their chips

    def numbers(self) -> dict[str, float]:
        """The numbers whose past is kept, by the names of their chips: shares, GB and degrees."""
        found = {"Memory": self.memory_gb[0]}
        if self.processor is not None:
            found["Processor"] = self.processor
        if self.card:
            found |= {"Card": self.card.busy, "Card heat": self.card.heat_c}
            found["Card memory"] = self.card.used_mb / 1024
        return found


class Machine:
    """Looks at the machine every few seconds on a thread of its own, so that no page waits for
    it."""

    def __init__(self, disk: Path, every_s: float = EVERY_S) -> None:
        self.disk, self.every_s = disk, every_s
        self.seen, self.past = Seen(), Past()
        self._before: tuple[float, float, float, float] | None = None
        self._stop = threading.Event()

    def look(self) -> Seen:
        """Looks once, and keeps what it saw."""
        now, mine = time.time(), time.process_time()
        busy, total = _ticks()
        seen = Seen(at=now, card=card(), threads=os.cpu_count() or 1, disk_gb=disk(self.disk))
        seen.memory_gb, seen.swap_gb = memory()
        if self._before:
            then, mine_then, busy_then, total_then = self._before
            seen.processor = (busy - busy_then) / max(total - total_then, 1.0)
            seen.own = (mine - mine_then) / max(now - then, 1e-3)
        self._before = (now, mine, busy, total)
        seen.trainings = trainings()
        seen.went = self.past.add(seen.numbers(), now)
        self.seen = seen
        return seen

    def start(self) -> None:
        """Keeps looking until stop()."""
        self.look()
        threading.Thread(target=self._keep_looking, name="machine", daemon=True).start()

    def _keep_looking(self) -> None:
        while not self._stop.wait(self.every_s):
            try:
                self.look()
            except (OSError, ValueError, subprocess.SubprocessError):
                # A disk or a log may be away for a moment, and the next look is soon.
                traceback.print_exc()

    def stop(self) -> None:
        self._stop.set()


def at_work(seen: Seen) -> bool:
    """Whether anything computes on the card, be it a test or a program that isn't ours. Between
    two parts of its work it pauses, so the card is free only once a minute or two were quiet."""
    if not seen.card:
        return False
    went = seen.went.get("Card")
    lately = [busy for busy in went.hour[-2:] if busy is not None] if went else []
    return max([seen.card.busy, *lately]) >= AT_WORK


def rows(seen: Seen) -> list[dict[str, str]]:
    """The machine in words, for where there is room to say more than a chip does."""
    card, (used, total) = seen.card, seen.memory_gb
    found = []
    if card:
        watts = f", drawing {card.watts:.0f} W" if card.watts is not None else ""
        found.append(("Graphics card", card.name + watts))
        memory = f"{card.used_mb / 1024:.1f} of {card.total_mb / 1024:.1f} GB in use"
        found.append(("Its memory", memory))
    found.append(("Processor", f"{seen.threads} threads"))
    found.append(("Memory", f"{used:.0f} of {total:.0f} GB in use"))
    if seen.own is not None:
        cost = f"{100 * seen.own:.1f} % of one processor thread, none of the card"
        found.append(("This page costs", cost))
    return [{"name": name, "value": value} for name, value in found]


# From the first of each pair on, a number is worth a look, and from the second it is wrong.
FULL = (0.85, 0.95)  # of the card's memory, or of the machine's
HOT_C = (80.0, 87.0)
BUSY = (0.9, 2.0)  # a busy processor is never wrong
LITTLE_DISK_GB = (25.0, 5.0)
IDLE = 0.5  # a training that leaves the card this idle is being held up by something
AT_WORK = (
    0.25  # what only draws windows, or a flight in 3D, mostly keeps the card less busy than this
)


def _look(value: float, worth_a_look: float, wrong: float) -> str:
    return "r" if value >= wrong else "y" if value >= worth_a_look else "g"


def chips(seen: Seen) -> list[dict[str, str]]:
    """The machine's numbers for the top of the screen, each with a colour as in the ground
    station: g well, y worth a look, r wrong, n nothing to say."""
    found = []
    if card := seen.card:
        held_up = "y" if card.busy < IDLE else "g"
        found.append(("Card", f"{percent(card.busy)} busy", held_up if seen.trainings else "n"))
        found.append(("Card memory", f"{percent(card.full)} full", _look(card.full, *FULL)))
        hot = "y" if card.held_by == "heat" else "g"  # some cards are made to stay cooler
        hot = max(hot, _look(card.heat_c, *HOT_C), key="gyr".index)
        found.append(("Card heat", f"{card.heat_c:.0f} °C", hot))
    else:
        found.append(("Card", "not found", "n"))
    if seen.processor is not None:
        busy = seen.processor
        found.append(("Processor", f"{percent(busy)} busy", _look(busy, *BUSY)))
    used, total = seen.memory_gb
    if total:
        found.append(("Memory", f"{percent(used / total)} full", _look(used / total, *FULL)))
    free, (little, none) = seen.disk_gb[0], LITTLE_DISK_GB
    found.append(("Disk", f"{free:,.0f} GB free", _look(-free, -little, -none)))
    return [{"name": name, "value": value, "look": look} for name, value, look in found]
