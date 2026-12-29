"""The ground station beside the dashboard: whether it runs, a look at it for other devices, and
starting it.

The station is a program of its own, `air65 station`, because nothing may hold up the pilot. The
page that is open on this computer talks to it directly, so the sticks, the stop and the video
don't pass through the dashboard, and a flight goes on if the dashboard ends.

Any other device goes through here. It is shown every flight, and can practise with a simulated
drone. A real drone is out of its reach: whatever is passed on is marked with AFAR, and the station
itself refuses all but a look to what has that mark, unless it flies a stand-in.
"""

import http.client
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

PORT = 8770  # where the station listens
SITE = 8780  # where the dashboard does, which serves the page of both
STATION = (sys.executable, "-m", "air65", "station")
KINDS = {"drone": (), "stand-in": ("--simulate",)}  # what can be started, and how that is told
PRACTICE = "stand-in"  # the one that another device can start
OURS = "X-Ground-Station"  # on every order from the site's own page
AFAR = "X-Ground-Station-Afar"  # on all that is passed on for another device
ORDERS = frozenset({"start", "stop", "land", "clear", "room", "choose", "save-delay", "close"})
# What another device can order of a stand-in. A delay goes into the setup file of the real drone.
AFAR_ORDERS = ORDERS - {"save-delay"}
# What another device may look at, and for how many seconds one answer does for all who ask.
LOOKS = {"state": 0.2, "scene": 1.0, "picture": 0.4}
# What it can ask besides, of a stand-in only.
AFAR_ASKS = frozenset({"flights", "flight", "report"})
MOST_TOLD = 1 << 16  # bytes that come with an order
PATIENCE_S = 2.0
SAID = 6  # lines of what a station printed, to say why it ended


class Answer(NamedTuple):
    """What the station answered to something that was passed on."""

    status: int
    kind: str
    body: bytes


class Station:
    """The station on this computer, whoever started it. `env` is what a station that is started
    here gets as its environment, `site` the port that its page is served on."""

    def __init__(
        self,
        kept: Path,
        port: int = PORT,
        site: int = SITE,
        env: Mapping[str, str] | None = None,
        program: Sequence[str] = STATION,
    ) -> None:
        self.kept, self.port, self.site = kept, port, site
        self.env, self.program = dict(os.environ if env is None else env), tuple(program)
        self._lock = threading.Lock()
        self._started: subprocess.Popen[bytes] | None = None
        self._listened = False  # whether the one that was started here has been seen to listen
        self._looks = {what: threading.Lock() for what in LOOKS}
        self._had: dict[str, tuple[float, bytes]] = {}

    @property
    def printed(self) -> Path:
        """The file that has what a station started here printed."""
        return self.kept / "station.out"

    def up(self) -> bool:
        """Whether something listens where the station does."""
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=PATIENCE_S):
                return True
        except OSError:
            return False

    def told(self) -> dict[str, Any]:
        """What the page needs to know of it. One that was started here and runs without
        listening is starting, or, if it has listened before, ending: after its last order a
        station needs a second or two to end, and none can be started until it has."""
        up, trouble = self.up(), ""
        with self._lock:
            code = self._started.poll() if self._started else 0
            self._listened = self._listened or (up and self._started is not None)
            between = self._started is not None and code is None and not up
            starting, ending = between and not self._listened, between and self._listened
        if code and not up:
            trouble = self._last_words() or f"it ended with {code}"
        told = {"up": up, "port": self.port, "starting": starting, "ending": ending}
        return told | {"trouble": trouble}

    def start(self, kind: str) -> bool:
        """Starts the station for the drone or for a stand-in, unless one runs. False if there is
        no such kind. It lives on when the dashboard ends, or a drone in the air would drop."""
        if kind not in KINDS:
            return False
        with self._lock:
            running = self._started is not None and self._started.poll() is None
            if running or self.up():
                return True
            asked = [*self.program, *KINDS[kind], "--port", str(self.port)]
            self.kept.mkdir(parents=True, exist_ok=True)
            self._listened = False
            with self.printed.open("wb") as out:
                self._started = subprocess.Popen(
                    [*asked, "--site", str(self.site)],
                    env=self.env,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,  # Ctrl-C in the dashboard's terminal is not for it
                )
        return True

    def look(self, what: str) -> bytes | None:
        """What the station says of itself, for a device that only looks on. However many ask,
        the station is asked no more often than LOOKS has it. None if it doesn't answer."""
        with self._looks[what]:
            at, had = self._had.get(what, (-LOOKS[what], b""))
            if time.monotonic() - at < LOOKS[what]:
                return had
            answer = self.pass_on("GET", what)
            if answer is None or answer.status != http.client.OK:
                return None
            self._had[what] = (time.monotonic(), answer.body)
            return answer.body

    def pass_on(
        self, method: str, what: str, body: bytes = b"", ours: str | None = None
    ) -> Answer | None:
        """Asks the station something for another device, marked as that. `ours` is what the
        device sent as OURS. None if the station doesn't answer."""
        marks = {AFAR: "1"} | ({OURS: ours} if ours else {})
        asking = http.client.HTTPConnection("127.0.0.1", self.port, timeout=PATIENCE_S)
        try:
            asking.request(method, f"/{what}", body or None, marks)
            answer = asking.getresponse()
            kind = answer.getheader("Content-Type", "application/octet-stream")
            return Answer(answer.status, kind, answer.read())
        except (OSError, http.client.HTTPException):
            return None
        finally:
            asking.close()

    def _last_words(self) -> str:
        try:
            said = self.printed.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return "\n".join(said[-SAID:])
