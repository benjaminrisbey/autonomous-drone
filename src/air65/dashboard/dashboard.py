"""A page in the browser that shows every training: its curves, its pilots and how it learns.

    air65 dashboard                        # then open http://localhost:8780
    air65 dashboard --runs runs ../elsewhere/runs
    air65 dashboard --also-as my-pc        # for a phone to look at it too: the last lines here

The site has three parts. In Training, Now is what is running and how far it is, Runs every run with
its settings, Pilots the pilots they made with their tests, and Compare some runs side by side.
Flights plays what was flown: logged flights, and runs that `air65 best-run` kept. Fly is the page
of the ground station, which is a program of its own (flying.py).

It only reads what trainings write and never uses the graphics card, so it can be opened and
closed while they run. A training that is running is found by itself, wherever it writes. Those of
another machine are shown as `air65 cluster fetch` last brought them here. Asked to, it flies a
finished pilot again on the processor to find where its drones crash, and keeps that in a folder
of its own.

It listens on this machine only. Another device sees it where a program on this machine hands the
page on under a name of its own, as Tailscale Serve does, and the dashboard was told that name:
such a device is shown everything, and can start nothing but practice with a simulated drone, and
have a flight log brought here from Google Drive, where logbook.py keeps copies.

With --door it stands on the internet instead, behind a program that speaks https. Then it answers
only under those names, whoever comes is asked for a password first (door.py), and nothing can be
flown. What it shows are copies: `air65 publish` sends them there.
"""

import argparse
import gzip
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterable
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, override
from urllib.parse import parse_qs, urlsplit

import numpy as np

from air65.leaving import leave_when_killed
from air65.paths import SMALL_MODEL
from air65.records.drive import Drive, DriveError
from air65.records.store import trainings
from air65.tracks import layouts
from air65.trials.ready import MOST_LOG, READY, Ready

from . import airtime, gauges, lessons, pilots, shown
from .answers import hung_up
from .door import COOKIE, STAYS_S, Door, RefusedError
from .flights import Flights, pilot_of
from .flying import (
    AFAR_ASKS,
    AFAR_ORDERS,
    LOOKS,
    MOST_TOLD,
    OURS,
    PRACTICE,
    Answer,
    Station,
)
from .flying import PORT as STATION_PORT
from .flying import SITE as PORT
from .jobs import Jobs
from .machine import Machine, at_work, rows
from .runs import Run, Runs, in_order
from .ways import sent
from .words import as_json, clock

if TYPE_CHECKING:
    from .played import Played

PAGE = Path(__file__).with_name("page")
KINDS = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".ico": "image/x-icon",
    ".png": "image/png",
    ".txt": "text/plain; charset=utf-8",
}
JPEG = "image/jpeg"
# What is as small as it gets already.
PACKED = (KINDS[".woff2"], KINDS[".ico"], KINDS[".png"], JPEG)
FRESH_S = 1.0  # the runs are read again at most this often, however many pages ask
SETTLED_S = 2.0  # once the page's files have stood unchanged so long, no update is half done
WORTH_PACKING = 2000  # bytes: a shorter answer fits in a packet or two as it is
MOST_COMPARED = 8  # as many as there are colours for them
UNASKED = 3  # that are compared where none are named
NUMBERS = "application/octet-stream"
MOST_SAID = 4096  # bytes that come with a password
ICONS = {"favicon.ico", "icon-192.png", "apple-touch-icon.png"}
FONTS = {"Large800.woff2", "Chakra600.woff2", "Chakra700.woff2"}
AT_THE_DOOR = ICONS | FONTS | {"site.css", "theme.js", "door.js", "icons.js"}
HANDED_ON = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host")


def kept() -> Path:
    """Where the dashboard keeps the flights it made, unless it is told another place."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "air65-dashboard"


def version(now: float) -> str | None:
    """A mark of the files that the page is made of, by which a page that is open notices that
    there is a newer one. None while they are being changed, when some may still be old."""
    try:
        files = [(file, file.stat()) for file in sorted(PAGE.iterdir()) if file.suffix in KINDS]
    except FileNotFoundError:
        return None  # one of them is just being replaced
    if any(now - stat.st_mtime < SETTLED_S for _, stat in files):
        return None
    marks = [(file.name, stat.st_size, stat.st_mtime_ns) for file, stat in files]
    return hashlib.sha256(repr(marks).encode()).hexdigest()[:16]


class Dashboard:
    """Everything the page can ask for."""

    def __init__(
        self,
        folders: list[Path],
        machine: Machine,
        jobs: Jobs,
        station: Station,
        drive: Drive | None = None,
        copies: bool = False,
    ) -> None:
        self.station, self.book = station, Runs(folders, copies)
        self.machine, self.jobs = machine, jobs
        self.played: Played | Ready
        if copies:  # on a server that has neither torch nor the memory for it
            self.played = Ready(folders[0])
        else:
            from . import played

            self.played = played.Played(self.book.folders, jobs.kept, drive or Drive())
        self._lock = threading.Lock()
        self._runs: list[Run] = []
        self._at = 0.0

    def runs(self, now: float) -> list[Run]:
        """Every run as it is now, the ones of running trainings among them."""
        with self._lock:
            if now - self._at >= FRESH_S:
                alive: dict[Path, float] = {}
                # What runs on this machine has nothing to do with what was sent to it.
                running = [] if self.book.copies else self.machine.seen.trainings
                for training in running:
                    for path in (training.log, training.pilot):
                        if path:
                            alive[path] = training.began
                            self.book.add(path.parent)
                self._runs, self._at = self.book.look(now, alive), now
            return self._runs

    def lead(self, runs: list[Run], now: float) -> Run | None:
        """The run to watch when none was chosen: the running one that began last, and one on this
        machine rather than on another, or else the one heard from last."""

        def last(run: Run) -> tuple[bool, bool, float, tuple[int | str, ...]]:
            # Those that began in the same minute are one batch: the first of them by name.
            batch = -((run.began or 0.0) // 60)
            return run.state(now) == "out of touch", bool(run.far), batch, in_order(run.name)

        alive = [run for run in runs if run.alive]
        if alive:
            return min(alive, key=last)
        return max(runs, key=lambda run: run.written, default=None)

    def flights(self, now: float) -> Flights:
        """The flights that were asked for, as they are now."""
        return Flights(self.jobs, now)

    def state(self, now: float, here: bool = True) -> dict[str, Any]:
        """What every screen shows: the machine, and each run in a line. `here` is whether the
        page that asks is open on this machine itself, where a flight can be asked for. `page`
        is for that page alone: which one the program would serve now."""
        runs, seen = self.runs(now), self.machine.seen
        lead, race = self.lead(runs, now), pilots.standard_pilot(self.book.folders, runs)
        machine, mine = rows(seen), [run.name for run in runs if run.alive and not run.far]
        if flying := self.jobs.making():
            where = f"{flying.pilot.stem} on {lessons.track(flying.circuit)}"
            machine.append({"name": "Flying for these screens", "value": where})
        return {
            "time": clock(now, seconds=True),
            "chips": gauges.told(seen, sorted(mine)),
            "card_in_use": bool(mine) or at_work(seen),
            "machine": machine,
            "machines": shown.machines(self.book.machines, runs, now),
            "race": race and pilots.told_of(race),
            "lead": lead and lead.key,
            "runs": [shown.summary(run, now) for run in runs],
            "flown": airtime.together(runs, now),
            "latest": self.played.latest(),
            "events": shown.events(runs, now),
            "folders": [str(folder) for folder in self.book.folders],
            "here": here,
            "only_shows": self.book.copies,
            "station": self.station.told(),
            "page": version(now),
        }

    def find(self, key: str, now: float) -> tuple[Run | None, list[Run]]:
        runs = self.runs(now)
        return next((run for run in runs if run.key == key), None), runs

    def run(self, key: str, now: float) -> dict[str, Any] | None:
        """Everything about one run."""
        run, runs = self.find(key, now)
        if run is None:
            return None
        card = run.far.card(run.name) if run.far else self.machine.seen.card
        full, race = card.full if card else None, pilots.standard_pilot(self.book.folders, runs)
        return shown.detail(run, runs, now, self.flights(now), full, race)

    def pilots(self, now: float) -> dict[str, Any]:
        """The table of tested pilots."""
        runs = self.runs(now)
        race = pilots.standard_pilot(self.book.folders, runs)
        return pilots.table(runs, self.book.elsewhere, race, now)

    def make(self, key: str, circuit: str, now: float) -> bool:
        """Has a run's pilot flown on a track to find where it crashes, unless it was. False if
        there is no such run, or if its screen offers no flight on that track: its pilot is gone,
        or was not tested there."""
        run, _ = self.find(key, now)
        if run is None or circuit not in self.flights(now).of(run):
            return False
        return self.jobs.ask(pilot_of(run), circuit)

    def compare(self, keys: list[str], now: float) -> dict[str, Any]:
        """Up to eight runs side by side: their curves, the settings they do not share, and how
        the later ones did against the first. With none named, that of the standard pilot, the
        run to watch and those of its sisters that there is room for, the tested ones first."""
        runs = self.runs(now)
        chosen = [run for key in dict.fromkeys(keys) for run in runs if run.key == key]
        if not chosen and (lead := self.lead(runs, now)):
            race = pilots.standard_pilot(self.book.folders, runs)
            sisters = sorted(lead.sisters, key=lambda run: not run.tests())
            best = [run for run in runs if race and (run is race.run or run.key == race.name)]
            some = [*best, lead, *sisters]
            chosen = [*{run.key: run for run in some}.values()][:UNASKED]
        return shown.compared(chosen[:MOST_COMPARED], now)

    def close(self) -> None:
        """Ends what it started: its looks at the machine, and a flight in the air."""
        self.machine.stop()
        self.jobs.close()


class Server(ThreadingHTTPServer):
    """Serves a dashboard on this machine only. `also_as` are the names under which a program on
    this machine hands its page on to other devices: `my-pc`, or `my-pc:8443` where that is on
    another port than a browser's own. With a `door` it listens to every machine that can reach it,
    and answers only to those names and to whoever the door lets in."""

    daemon_threads = True

    def __init__(
        self,
        port: int,
        dashboard: Dashboard,
        also_as: Iterable[str] = (),
        door: Door | None = None,
    ) -> None:
        self.dashboard = dashboard  # first: a port that cannot be had closes the server at once
        self.door = door
        super().__init__(("0.0.0.0" if door else "127.0.0.1", port), Handler)  # noqa: S104
        own = () if door else ("localhost", "127.0.0.1")
        self.here = frozenset(f"{name}:{self.server_port}" for name in own)
        self.also_as = frozenset(name.lower() for name in also_as)

    @override
    def server_close(self) -> None:
        super().server_close()
        self.dashboard.close()

    @override
    def handle_error(self, request: Any, client_address: Any) -> None:
        """Writes down an answer that failed, as any server does. A browser that left before its
        answer was whole is none: a page that is closed in the middle of a question does that."""
        if isinstance(sys.exception(), ConnectionError):
            return
        super().handle_error(request, client_address)


class Handler(BaseHTTPRequestHandler):
    """Answers the page's questions with GET. What it does when asked, with POST, is to have a
    flight made or the ground station started, and that only for a page that is open on this
    machine itself. Another device can start and fly a simulated drone, and nothing else."""

    @property
    def serving(self) -> Server:
        """The server that made this handler, which is a dashboard's: no other is given them."""
        if not isinstance(self.server, Server):
            raise TypeError("only a dashboard's server can answer with these handlers")
        return self.server

    def do_GET(self) -> None:
        if not self._ours():
            return
        url = urlsplit(self.path)
        if not self._let_in(url.path):
            return
        asked = {name: values[0] for name, values in parse_qs(url.query).items()}
        board, now = self.serving.dashboard, time.time()
        match url.path:
            case "/":
                self._file(PAGE / "index.html")
            case "/state":
                self._json(board.state(now, self._here()))
            case "/run":
                self._json(board.run(asked.get("name", ""), now))
            case "/pilots":
                self._json(board.pilots(now))
            case "/compare":
                self._json(board.compare(asked.get("runs", "").split(","), now))
            case "/flights":
                self._file(PAGE / "flights.html")
            case "/flights/list":
                self._json(board.played.listed())
            case "/flights/tracks":
                self._json(layouts.drawn())
            case "/flights/drive":
                self._json(board.played.in_drive())
            case "/flights/run":
                self._flight(asked.get("run", ""))
            case "/flights/way":
                self._way(asked.get("run", ""))
            case "/flights/sheet":
                self._sheet(asked.get("run", ""), asked.get("n", ""))
            case "/flights/room":
                self._room("told", "application/json")
            case "/flights/room.bin":
                self._room("numbers", NUMBERS)
            case "/flights/room.jpg":
                self._room("picture", JPEG)
            case "/flights/drone":
                self._send(np.load(SMALL_MODEL).astype("<f4").tobytes(), NUMBERS)
            case path if path.startswith("/station/"):
                self._look_on(path.removeprefix("/station/"), url.query)
            case path if path.startswith("/page/"):
                self._file(PAGE / path.removeprefix("/page/"))
            case _:
                self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._ours():
            return
        url = urlsplit(self.path)
        if self.serving.door and url.path == "/door":
            self._knock(self.serving.door)
            return
        if not self._let_in(url.path):
            return
        asked = {name: values[0] for name, values in parse_qs(url.query).items()}
        order = url.path.removeprefix("/station/")
        if url.path.startswith("/station/") and order in AFAR_ORDERS:
            self._pass_on_order(order)
            return
        if url.path == "/flights/fetch":
            self._fetch(asked.get("id", ""))
            return
        practice = url.path == "/station/run" and asked.get("kind") == PRACTICE
        if not (practice or self._here()):
            self.send_error(  # which ends what it is given to explain with a full stop itself
                HTTPStatus.FORBIDDEN,
                explain="Only a page that is open on the dashboard's own machine can ask for that",
            )
            return
        wanted = [asked.get(name, "") for name in ("run", "circuit")]
        if url.path == "/flights/open":
            self._open(asked.get("name", ""))
            return
        board = self.serving.dashboard
        match url.path:
            case "/station/run":
                done = board.station.start(asked.get("kind", ""))
            case "/make":
                done = board.make(*wanted, time.time())
            case _:
                done = False
        if done:
            self._json({"asked": True})
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _let_in(self, path: str) -> bool:
        """Whether this browser may see more than the door. If not, it is answered here."""
        door = self.serving.door
        if door is None:
            return True
        if path == "/door":
            self._file(PAGE / "door.html")
            return False
        if path.removeprefix("/page/") in AT_THE_DOOR:
            return True
        try:
            shown = SimpleCookie(self.headers.get("Cookie", "")).get(COOKIE)
        except CookieError:
            shown = None
        if door.lets_in(shown.value if shown else None):
            if not path.startswith("/station/"):
                return True
            self.close_connection = True
            self.send_error(HTTPStatus.NOT_FOUND)  # flying is for the computers at home
            return False
        self.close_connection = True  # what else it sends is not read
        if self.command == "GET" and path in ("/", "/flights"):
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", "/door")
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        else:
            self.send_error(HTTPStatus.UNAUTHORIZED)
        return False

    def _knock(self, door: Door) -> None:
        """Takes a password, or says why it isn't taken."""
        size = int(self.headers.get("Content-Length") or 0)
        try:
            said = json.loads(self.rfile.read(size)) if 0 < size <= MOST_SAID else {}
            password, code = str(said["password"]), str(said.get("code") or "")
        except (ValueError, KeyError, TypeError, AttributeError):
            self.close_connection = True
            self.send_error(HTTPStatus.BAD_REQUEST)
            return
        # The last address is the one that the program in front of this one saw itself.
        address = self.headers.get("X-Forwarded-For", "").rsplit(",", 1)[-1].strip()
        try:
            given = door.choose(code, password) if code else door.enter(password, address)
        except RefusedError as error:
            self._json({"why": str(error)})
            return
        stays = f"Max-Age={STAYS_S:.0f}; Path=/; Secure; HttpOnly; SameSite=Lax"
        self._send(b"{}", "application/json", cookie=f"{COOKIE}={given}; {stays}")

    def _look_on(self, what: str, query: str) -> None:
        """The ground station as another device is shown it. A page that names itself flies a
        stand-in, and is answered by the station each time."""
        station = self.serving.dashboard.station
        if what in AFAR_ASKS or (what == "state" and query):
            self._passed_on(station.pass_on("GET", f"{what}?{query}"))
            return
        said = station.look(what) if what in LOOKS else None
        if said is None:
            self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self._send(
                said, "application/octet-stream" if what == "picture" else "application/json"
            )

    def _pass_on_order(self, what: str) -> None:
        """Hands an order of another device to the station, which takes it for a stand-in only."""
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 <= size <= MOST_TOLD:
            self.close_connection = True  # what it sends is not read
            self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        station, told = self.serving.dashboard.station, self.rfile.read(size)
        self._passed_on(station.pass_on("POST", what, told, self.headers.get(OURS)))

    def _passed_on(self, answer: Answer | None) -> None:
        """Gives a device what the station answered it."""
        if answer is None:
            self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self._send(answer.body, answer.kind, answer.status)

    def _open(self, name: str) -> None:
        """Takes a log that was chosen on the page, or says why it can't be played."""
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MOST_LOG:
            self.close_connection = True  # what it sends is not read
            self._json({"why": f"a log can have {MOST_LOG >> 20} MB at the most, and not nothing"})
            return
        try:
            self._json({"key": self.serving.dashboard.played.open(name, self.rfile.read(size))})
        except ValueError as error:
            self._json({"why": str(error)})

    def _fetch(self, id_: str) -> None:
        """Brings a log from Google Drive, or says why it can't."""
        try:
            self._json({"key": self.serving.dashboard.played.fetch(id_)})
        except (DriveError, ValueError, OSError) as error:
            self._json({"why": str(error)})

    def _ours(self) -> bool:
        """Whether the request came to the dashboard under a name of its own and, if a page sent
        it, from the dashboard's page under such a name. Otherwise a page of another site, open
        in the same browser, could read the runs or have flights made. Answers 403 if not."""
        server, host = self.serving, self.headers.get("Host", "").lower()
        if host in server.here:
            names, schemes = server.here, ("http",)
        else:  # handed on, and that perhaps as https
            names, schemes = server.also_as, ("http", "https")
        pages = {f"{scheme}://{name}" for scheme in schemes for name in names}
        origin = self.headers.get("Origin")
        if host in names and (origin is None or origin.lower() in pages):
            return True
        self.send_error(
            HTTPStatus.FORBIDDEN,
            explain="The dashboard answers to localhost and to the names given it with --also-as",
        )
        return False

    def _here(self) -> bool:
        """Whether the request came from this machine itself: under the machine's own name, and
        not handed on by a program that lets other devices in."""
        local = self.headers.get("Host", "").lower() in self.serving.here
        return local and not any(mark in self.headers for mark in HANDED_ON)

    def _json(self, told: Any) -> None:
        if told is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send(as_json(told), "application/json")

    def _file(self, path: Path) -> None:
        # Only the files of the page itself, by their names: no path can lead out of its folder.
        if path.parent != PAGE or path.suffix not in KINDS or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send(path.read_bytes(), KINDS[path.suffix])

    def _flight(self, key: str) -> None:
        """All that is told of a flight, with its score. Only a page on this machine has the video
        of a logged one made ready, as with every other thing that takes work."""
        played = self.serving.dashboard.played
        try:
            if isinstance(played, Ready):
                body = played.flight(key)
            else:
                body = played.flight(key, self._here(), lambda: hung_up(self.connection))
        except (OSError, ValueError):  # a file of the drone's can be damaged
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if body is None:
            self.close_connection = True  # nobody is there to be answered
        else:
            self._send(body, "application/json", packed=True)

    def _way(self, key: str) -> None:
        """The way that a flight took, for its picture among the others."""
        board = self.serving.dashboard
        try:
            if isinstance(board.played, Ready):
                body = sent(board.book.folders[0] / READY, key)
            else:
                body = board.played.way(key, lambda: hung_up(self.connection))
        except (OSError, ValueError, KeyError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if body is None:
            self.close_connection = True
        else:  # the page asks for it with when the flight was written, so it stays as it is
            self._send(body, "application/json", keep=True)

    def _sheet(self, key: str, number: str) -> None:
        """Some of the pictures that the network got in a flight."""
        try:
            picture = self.serving.dashboard.played.sheet(key, int(number))
        except (OSError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        # The page asks for it with when the flight was written, so it stays as it is.
        self._send(picture, JPEG, keep=True)

    def _room(self, part: str, kind: str) -> None:
        """A part of the room that every flight is shown in."""
        try:
            self._send(getattr(self.serving.dashboard.played.room(), part), kind)
        except FileNotFoundError:  # none was sent here yet
            self.send_error(HTTPStatus.NOT_FOUND)

    def _send(
        self,
        body: bytes,
        kind: str,
        status: int = HTTPStatus.OK,
        *,
        keep: bool = False,
        cookie: str = "",
        packed: bool = False,
    ) -> None:
        """Answers with this body, which may be `packed` with gzip already."""
        self.send_response(status)
        self.send_header("Content-Type", kind)
        # A look at many runs is long, and a phone may pay for each: packed it is a tenth.
        taken = "gzip" in self.headers.get("Accept-Encoding", "")
        if packed and not taken:
            body, packed = gzip.decompress(body), False
        elif taken and not packed and len(body) >= WORTH_PACKING and kind not in PACKED:
            body, packed = gzip.compress(body, compresslevel=1), True
        if packed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=86400" if keep else "no-store")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        """Says nothing: the page asks every two seconds."""


def serve(
    folders: list[Path],
    port: int,
    kept: Path,
    also_as: Iterable[str] = (),
    station: Station | None = None,
    door: Door | None = None,
) -> Server:
    """A server for the dashboard of these folders, which keeps the flights it makes in `kept`
    and also answers other devices, under the names `also_as`, or through the `door` the whole
    internet. Not yet serving. Raises OSError if the port cannot be had."""
    machine = Machine(disk=next((folder for folder in folders if folder.exists()), Path.home()))
    station = station or Station(kept)
    board = Dashboard(folders, machine, Jobs(kept), station, copies=door is not None)
    server = Server(port, board, also_as, door)
    station.site = server.server_port
    machine.start()
    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", metavar="FOLDER")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--kept", type=Path, default=kept(), help="where to keep the flights it makes"
    )
    parser.add_argument(
        "--also-as",
        nargs="+",
        default=[],
        metavar="NAME",
        help="names under which a program on this machine hands the page on to other devices, "
        "as Tailscale Serve does. They are shown everything and can fly a simulated drone",
    )
    parser.add_argument(
        "--station-port", type=int, default=STATION_PORT, help="where the ground station listens"
    )
    parser.add_argument(
        "--door",
        type=Path,
        metavar="FOLDER",
        help="stand on the internet, behind a program that speaks https, and ask for the password "
        "that this folder keeps: see `air65 door --help`",
    )
    args = parser.parse_args()
    if args.door and not args.also_as:
        parser.error("--door needs --also-as with the name that the site has on the internet")
    # The ground station looks at the drone's pictures on the card, so it gets things as they are.
    station = Station(args.kept, args.station_port, env=dict(os.environ))
    # The card belongs to the trainings. Nothing here asks torch for it, and with this torch could
    # not have it either.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not args.door:  # which has no torch, and works nothing out
        import torch

        # Every request has a thread of its own, and each would start one more for each core.
        torch.set_num_threads(1)
    door = Door(args.door) if args.door else None
    try:
        server = serve(args.runs or trainings(), args.port, args.kept, args.also_as, station, door)
    except OSError as error:
        parser.error(
            f"port {args.port} cannot be had: {error.strerror or error}. If a dashboard is "
            f"running already, it is at http://localhost:{args.port}. Else give another --port"
        )
    leave_when_killed()
    print(f"http://localhost:{server.server_port} shows the trainings. Ctrl-C ends it.", flush=True)
    if server.also_as:
        names = ", ".join(sorted(server.also_as))
        told = f"Other devices may look at it, and practise in Fly, under these names: {names}"
        if door:
            told = f"Whoever knows the password may look at it under these names: {names}"
        print(told, flush=True)
    # So that whoever looks at the flights first needn't wait for it.
    threading.Thread(target=server.dashboard.played.listed, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
