"""A page in the browser that shows every training: its curves, its pilots and how it learns.

    air65 dashboard                        # then open http://localhost:8780
    air65 dashboard --runs runs ../elsewhere/runs

Now is what is running and how far it is, Runs every run with its settings, Pilots the pilots they
made with their tests, Compare some runs side by side, and Guide how the learning works.

It only reads what trainings write and never uses the graphics card, so it can be opened and
closed while they run. A training that is running is found by itself, wherever it writes. Asked
to, it flies a finished pilot again on the processor, for a replay or to find where its drones
crash, and keeps that in a folder of its own.
"""

import argparse
import json
import os
import signal
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, override
from urllib.parse import parse_qs, urlsplit

from . import guide, lessons, pilots, saved, shown
from .flights import Flights, pilot_of
from .jobs import KINDS as FLIGHTS
from .jobs import Jobs
from .machine import Machine, chips, rows
from .replays import keyed, replays
from .runs import Run, Runs, sisters
from .words import clean, clock

PAGE = Path(__file__).with_name("page")
PORT = 8780
KINDS = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
FRESH_S = 1.0  # the runs are read again at most this often, however many pages ask
MOST_COMPARED = 3


def kept() -> Path:
    """Where the dashboard keeps the flights it made, unless it is told another place."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "air65-dashboard"


class Dashboard:
    """Everything the page can ask for."""

    def __init__(self, folders: list[Path], machine: Machine, jobs: Jobs) -> None:
        self.book, self.machine, self.jobs = Runs(folders), machine, jobs
        self._lock = threading.Lock()
        self._runs: list[Run] = []
        self._at = 0.0

    def runs(self, now: float) -> list[Run]:
        """Every run as it is now, the ones of running trainings among them."""
        with self._lock:
            if now - self._at >= FRESH_S:
                alive: dict[Path, float] = {}
                for training in self.machine.seen.trainings:
                    for path in (training.log, training.pilot):
                        if path:
                            alive[path] = training.began
                            self.book.add(path.parent)
                self._runs, self._at = self.book.look(now, alive), now
            return self._runs

    def lead(self, runs: list[Run]) -> Run | None:
        """The run to watch when none was chosen: the running one that began last, or else the
        one heard from last."""
        alive = [run for run in runs if run.alive]
        if alive:  # those that began in the same minute are one batch: the first by name
            return min(alive, key=lambda run: (-((run.began or 0.0) // 60), run.name))
        return runs[0] if runs else None

    def flights(self, now: float) -> Flights:
        """The replays there are and the flights being made, as they are now."""
        return Flights(self.jobs, replays(self.book.folders, self.jobs.kept), now)

    def state(self, now: float) -> dict[str, Any]:
        """What every screen shows: the machine, and each run in a line."""
        runs, seen = self.runs(now), self.machine.seen
        lead, race = self.lead(runs), pilots.race_window(self.book.folders, runs)
        machine = rows(seen)
        if flying := self.jobs.making():
            where = f"{flying.pilot.stem} on {lessons.track(flying.circuit)}"
            machine.append({"name": "Flying for these screens", "value": where})
        return {
            "time": clock(now, seconds=True),
            "chips": chips(seen),
            "card_in_use": any(run.alive for run in runs),
            "machine": machine,
            "race": race and pilots.told_of(race),
            "lead": lead and lead.key,
            "runs": [shown.summary(run, runs, now) for run in runs],
            "events": shown.events(runs, now),
            "folders": [str(folder) for folder in self.book.folders],
        }

    def find(self, key: str, now: float) -> tuple[Run | None, list[Run]]:
        runs = self.runs(now)
        return next((run for run in runs if run.key == key), None), runs

    def run(self, key: str, now: float) -> dict[str, Any] | None:
        """Everything about one run."""
        run, runs = self.find(key, now)
        if run is None:
            return None
        card = self.machine.seen.card
        return shown.detail(run, runs, now, self.flights(now), card.full if card else None)

    def pilots(self, now: float) -> dict[str, Any]:
        """The table of tested pilots."""
        runs = self.runs(now)
        race = pilots.race_window(self.book.folders, runs)
        return pilots.table(runs, self.book.elsewhere, race, now, self.flights(now))

    def replay(self, key: str) -> Path | None:
        """The replay page that a screen links to by that key, if there is one."""
        return keyed(key, replays(self.book.folders, self.jobs.kept))

    def make(self, kind: str, key: str, circuit: str, now: float) -> bool:
        """Has a flight made of a run's pilot on a track, unless there is one. False if there is
        no such kind of flight or run, or if its screen offers no flight on that track: its pilot
        is gone, or was not tested there."""
        run, _ = self.find(key, now)
        if run is None or kind not in FLIGHTS or circuit not in self.flights(now).of(run):
            return False
        return self.jobs.ask(kind, pilot_of(run), circuit)

    def compare(self, keys: list[str], now: float) -> dict[str, Any]:
        """Up to three runs side by side: their curves, the settings they do not share, and how
        the later ones did against the first. With none named, the run to watch and its
        sisters."""
        runs = self.runs(now)
        chosen = [run for key in dict.fromkeys(keys) for run in runs if run.key == key]
        if not chosen and (lead := self.lead(runs)):
            chosen = [lead, *sisters(lead, runs)]
        return shown.compared(chosen[:MOST_COMPARED], runs, now)

    def guide(self, key: str | None, now: float) -> dict[str, Any]:
        """What the Guide screen explains, about one run if it is named."""
        run, runs = self.find(key, now) if key else (None, self.runs(now))
        run = run or self.lead(runs)
        shapes = saved.shapes(pilot_of(run)) if run else None
        return guide.guide(run, shapes)

    def close(self) -> None:
        """Ends what it started: its looks at the machine, and a flight in the air."""
        self.machine.stop()
        self.jobs.close()


class Server(ThreadingHTTPServer):
    """Serves a dashboard to this machine only."""

    daemon_threads = True

    def __init__(self, port: int, dashboard: Dashboard) -> None:
        self.dashboard = dashboard  # first: a port that cannot be had closes the server at once
        super().__init__(("127.0.0.1", port), Handler)

    @override
    def server_close(self) -> None:
        super().server_close()
        self.dashboard.close()


class Handler(BaseHTTPRequestHandler):
    """Answers the page's questions with GET. The one thing it does when asked, with POST, is to
    have a flight made."""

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
        asked = {name: values[0] for name, values in parse_qs(url.query).items()}
        board, now = self.serving.dashboard, time.time()
        match url.path:
            case "/":
                self._file(PAGE / "index.html")
            case "/state":
                self._json(board.state(now))
            case "/run":
                self._json(board.run(asked.get("name", ""), now))
            case "/pilots":
                self._json(board.pilots(now))
            case "/compare":
                self._json(board.compare(asked.get("runs", "").split(","), now))
            case "/guide":
                self._json(board.guide(asked.get("name"), now))
            case "/replay":
                page = board.replay(asked.get("page", ""))
                if page:
                    self._send(page.read_bytes(), KINDS[".html"])
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            case path if path.startswith("/page/"):
                self._file(PAGE / path.removeprefix("/page/"))
            case _:
                self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if not self._ours():
            return
        url = urlsplit(self.path)
        asked = {name: values[0] for name, values in parse_qs(url.query).items()}
        wanted = (asked.get(name, "") for name in ("kind", "run", "circuit"))
        if url.path == "/make" and self.serving.dashboard.make(*wanted, time.time()):
            self._json({"asked": True})
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def _ours(self) -> bool:
        """Whether the request came to this machine under its own name and, if a page sent it,
        from this dashboard's page. Otherwise a page of another site, open in the same browser,
        could read the runs or have flights made. Answers 403 if not."""
        here = {f"{name}:{self.serving.server_port}" for name in ("localhost", "127.0.0.1")}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in here and (origin is None or origin[7:] in here):
            return True
        self.send_error(HTTPStatus.FORBIDDEN)
        return False

    def _json(self, told: Any) -> None:
        if told is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = json.dumps(clean(told), separators=(",", ":"), allow_nan=False).encode()
        self._send(body, "application/json")

    def _file(self, path: Path) -> None:
        # Only the files of the page itself, by their names: no path can lead out of its folder.
        if path.parent != PAGE or path.suffix not in KINDS or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        self._send(path.read_bytes(), KINDS[path.suffix])

    def _send(self, body: bytes, kind: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    @override
    def log_message(self, format: str, *args: Any) -> None:
        """Says nothing: the page asks every two seconds."""


def serve(folders: list[Path], port: int, kept: Path) -> Server:
    """A server for the dashboard of these folders, which keeps the flights it makes in `kept`.
    Not yet serving. Raises OSError if the port cannot be had."""
    machine = Machine(disk=next((folder for folder in folders if folder.exists()), Path.home()))
    server = Server(port, Dashboard(folders, machine, Jobs(kept)))
    machine.start()
    return server


def _asked_to_go(_signal: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", default=[Path("runs")], metavar="FOLDER")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--kept", type=Path, default=kept(), help="where to keep the flights it makes"
    )
    args = parser.parse_args()
    # The card belongs to the trainings. Nothing here asks torch for it, and with this torch
    # could not have it either.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        server = serve(args.runs, args.port, args.kept)
    except OSError as error:
        parser.error(
            f"port {args.port} cannot be had: {error.strerror or error}. If a dashboard is "
            f"running already, it is at http://localhost:{args.port}. Else give another --port"
        )
    signal.signal(signal.SIGTERM, _asked_to_go)  # so that kill ends it as Ctrl-C does
    print(f"http://localhost:{server.server_port} shows the trainings. Ctrl-C ends it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
