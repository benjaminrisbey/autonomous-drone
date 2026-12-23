"""Watch the simulator fly, live, in a browser.

    uv run python -m air65.viewer            then open http://localhost:8765
    uv run python -m air65.viewer --record flight.html --seconds 20

The simulation runs here, in real time. A trained policy steers, or the scripted pilot.
The page only draws it. --record writes one file that replays a flight with no server.
Drawing uses three.js from a CDN, so the browser needs the internet.
"""

import argparse
import contextlib
import json
import math
import threading
import time
import traceback
from base64 import b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch
from torch import Tensor

from .course import Room, Tracks, random_tracks
from .landing import gentle
from .mapping import LOOP_PATIENCE_S
from .params import AIR65
from .paths import DETECTOR, SAVED
from .pilot import ScriptedPilot
from .policy import Policy
from .race import PATIENCE_S, Race
from .real import EXACT, REAL, LearnedPilot, assorted
from .sim import Sim

PAGE = Path(__file__).with_name("viewer.html")
MODEL = Path(__file__).with_name("air65.glb")
POLICIES = {
    "finding": SAVED / "seeing.pt",
    "seeing": SAVED / "seeing.pt",
    "real": SAVED / "real.pt",
    "first": SAVED / "first.pt",
}
BY_CAMERA = ("finding", "seeing")  # the first is not told where the gates are
SHOW_EVERY = 2  # radio frames for each picture: 50 a second
SPEEDS = (1.5, 5.5)
LAPS = 10  # by camera, before it lands
BOARD = 10  # how many of a drone's latest laps the page is sent
AGAIN_S, LANDED_S = 2.0, 8.0  # how long a drone lies there after a crash, and stands after landing
# What a drone is doing, by its place here, and what the page is told about each drone, in order.
PHASES = ("look", "slow", "race", "landing", "landed", "crashed")
LOOK, SLOW, RACE, LANDING, LANDED, CRASHED = range(len(PHASES))
STATE = (
    "phase",
    "time",  # s since its start
    "speed",  # m/s
    "height",  # m
    "volts",
    "charge",  # 0 to 1
    "laps",  # finished; the slow one doesn't count
    "part",  # gates passed in this lap
    "next",  # the gate it is due at
    "last",  # s, its latest lap, or null
    *("rear right", "front right", "rear left", "front left"),  # motor commands, 0 to 1
)
SAME_GATE_M = 1.5  # a gate on its map this near to a real one is meant to be that one


def laid_over(own: Tensor, gates: Tensor, *more: Tensor) -> tuple[Tensor, ...]:
    """A drone's own map (g, 4: x, y, z, heading), moved as one piece so that it fits the gates (k, 3)
    best, and any other places (3,) moved along with it.

    A map the drone made has its own zero and its own north, which drift a little. That does no harm,
    since it flies by where things are from itself, but drawn as they are, all gates would slide about
    together. What is left after this is how well it knows the gates."""
    apart = (own[:, None, :3] - gates).norm(dim=-1)
    near, which = apart.min(-1)
    same = near < SAME_GATE_M
    if not same.any():
        return own, *more
    mine, true = own[same, :3], gates[which[same]]
    centre, goal = mine.mean(0), true.mean(0)
    a, b = mine - centre, true - goal
    cross = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    angle = torch.atan2(cross, (a[:, :2] * b[:, :2]).sum()) * (len(mine) > 1)
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    turned = torch.stack((c, -s, zero, s, c, zero, zero, zero, one)).view(3, 3)
    places = (own[:, :3] - centre) @ turned.T + goal
    return (
        torch.cat((places, own[:, 3:] + angle), -1),
        *((turned @ (p - centre)) + goal for p in more),
    )


def can_fly(who: str) -> bool:
    return POLICIES[who].exists() and (who not in BY_CAMERA or torch.cuda.is_available())


class Flight:
    """The drones being watched, all on the same track."""

    def __init__(self, drones: int, speed: float, tracks: Tracks, want: tuple[int, str, bool]):
        self.tracks, self.drones, self.speed = tracks, drones, speed
        # What the page asked for last: the track (0 is the oval), who flies, and whether with
        # real-life delays, errors and differences.
        self.want = want
        self.frame = 0
        self.by_camera = {}  # the race and pilot for each way of that: slow to make, so made once
        self.set_up()

    @property
    def picture_s(self) -> float:
        """The time from one picture to the next."""
        return SHOW_EVERY * self.sim.stick_dt

    def set_up(self) -> None:
        self.now = self.want
        self.track, self.who, self.real = self.now
        n = self.drones
        # Spread out round the track, but not taking off right under a gate.
        place = torch.arange(n) * self.tracks.count[self.track].item() / n
        self.start = torch.floor(place) + 0.25 + 0.45 * (place % 1.0)
        if self.who in BY_CAMERA:
            self.see()
        else:
            self.know()
        self.down_since = torch.zeros(n, device=self.sim.device)
        self.landed = torch.zeros(n, dtype=torch.bool, device=self.sim.device)
        self.lap_times: list[list[float]] = [[] for _ in range(n)]
        self.restart(torch.ones(n, dtype=torch.bool, device=self.sim.device))

    def see(self) -> None:
        """Sets up flying by camera. The filter is too slow for real time without the GPU."""
        from .fast import FastSim
        from .seeing import SeeingPilot

        self.start = self.start.cuda()
        if self.who not in self.by_camera:
            finding = self.who == "finding"
            t = self.tracks
            tracks = Tracks(t.room, t.middles.cuda(), t.headings.cuda(), t.count.cuda())
            sim = FastSim(assorted(AIR65, self.drones, seed=1), self.drones)
            race = Race(sim, tracks, patience_s=LOOP_PATIENCE_S if finding else PATIENCE_S)
            pilot = SeeingPilot(
                race,
                Policy.load(POLICIES[self.who]),
                laps=LAPS,
                draw="first",
                find_gates=finding,
                loop=finding,
            )
            self.by_camera[self.who] = race, pilot
            pilot.warm_up()
        self.race, self.pilot = self.by_camera[self.who]
        self.sim = self.race.sim

    def know(self) -> None:
        """Sets up flying with everything known."""
        n = self.drones
        self.sim = Sim(assorted(AIR65, n, seed=1) if self.real else AIR65, n)
        self.race = Race(self.sim, self.tracks)
        if self.who == "script":
            self.pilot = ScriptedPilot(self.sim, self.race.mine, self.start, self.speed)
        else:
            conditions = REAL if self.real else EXACT
            self.pilot = LearnedPilot(self.race, Policy.load(POLICIES[self.who]), conditions)

    def restart(self, mask: torch.Tensor) -> None:
        for i in mask.nonzero()[:, 0].tolist():
            self.lap_times[i] = []
        self.race.start_on_floor(mask, torch.full_like(self.race.next_gate, self.track), self.start)
        if self.who == "script":
            self.pilot.restart(mask)
        else:
            self.pilot.forget(mask)

    def advance(self) -> None:
        if self.want != self.now:
            self.set_up()
        if self.who == "script":
            self.pilot.speed = self.speed
        for _ in range(SHOW_EVERY):
            sticks, s = self.pilot.sticks(), self.sim
            before = s.position.clone(), s.velocity.clone(), s.attitude.clone(), s.crashed.clone()
            done = self.race.step(sticks).done
            if self.who in BY_CAMERA:
                new = s.crashed & ~before[3] & self.pilot.lander.down
                self.landed = (self.landed & s.crashed) | (new & gentle(*before[:3]))
            self.frame += 1
        # Start again a while after a crash or a landing, or with a fresh battery when it runs low.
        self.down_since = torch.where(done, self.down_since + self.picture_s, 0.0)
        again = self.down_since > torch.where(self.landed, LANDED_S, AGAIN_S)
        if again.any():
            self.restart(again)

    def setup(self) -> dict:
        track, tracks = self.track, self.race.tracks
        room, used = tracks.room, tracks.count[track]
        middles = tracks.middles[track, :used].tolist()
        headings = tracks.headings[track, :used].tolist()
        return {
            "now": self.now,
            "pilots": [who for who in POLICIES if can_fly(who)] + ["script"],
            "gates": [
                {"position": p, "heading": h} for p, h in zip(middles, headings, strict=True)
            ],
            "opening": room.gate_opening_m,
            "board": room.gate_board_m,
            "room": [room.length_m, room.width_m, room.ceiling_m],
            "drones": self.sim.n,
            "speeds": SPEEDS,
            "speed": self.speed,
            "dt": self.picture_s,
            "phases": PHASES,
            "state": STATE,
            "laps": LAPS if self.who in BY_CAMERA else None,
        }

    def progress(self) -> tuple[Tensor, Tensor, Tensor]:
        """For each drone: what it is doing, how many laps it has finished, and how many gates it
        has passed since."""
        s, race = self.sim, self.race
        passed, count = race.gates_passed, race.mine.count
        phase = torch.full_like(passed, RACE)
        if self.who == "finding":  # its fast laps are counted from the end of the slow one
            sight = self.pilot.sight
            explorer = sight.explorer
            racing = explorer.done & ~sight.fresh
            looking = sight.fresh | ((explorer.count == 0) & (explorer.target < 0))
            phase = torch.where(racing, RACE, torch.where(looking, LOOK, SLOW))
            passed, count = sight.passed * racing, explorer.count.clamp(min=1)
        since = (passed - 1).clamp(min=0)
        laps, part = since // count, since % count
        if self.who == "finding":
            part = torch.where(phase == SLOW, explorer.count, part)
        if self.who in BY_CAMERA:
            phase = torch.where(self.pilot.lander.down, LANDING, phase)
        phase = torch.where(s.crashed, torch.where(self.landed, LANDED, CRASHED), phase)
        return phase, laps, part

    def picture(self) -> dict:
        s, race = self.sim, self.race
        phase, laps, part = self.progress()
        columns = (
            phase,
            race.time,
            s.velocity.norm(dim=-1),
            -s.position[:, 2],
            s.voltage,
            s.charge,
            laps,
            part,
            race.next_gate,
            race.lap_time,  # nan before the first lap
        )
        state = torch.cat((torch.stack([c.float() for c in columns], -1), s.commands.float()), -1)
        parts = [s.position, s.attitude, state]
        if self.who in BY_CAMERA:
            parts += self.beliefs()
        # All at once: every trip to the GPU takes a while.
        numbers = torch.cat([p.float().flatten() for p in parts]).tolist()

        def rows(width: int, digits: int) -> list[list[float]]:
            nonlocal numbers
            size = width * s.n
            taken, numbers = numbers[:size], numbers[size:]
            return [
                [None if math.isnan(v) else round(v, digits) for v in taken[i : i + width]]
                for i in range(0, size, width)
            ]

        places, attitudes = rows(3, 4), rows(4, 4)
        states = rows(len(STATE), 3)
        for times, now in zip(self.lap_times, states, strict=True):
            done = int(now[STATE.index("laps")])
            if done > len(times):
                times.append(now[STATE.index("last")])
        picture = {
            "t": round(self.frame * self.sim.stick_dt, 2),
            "now": self.now,
            "poses": [p + q for p, q in zip(places, attitudes, strict=True)],
            "state": states,
            "laps": [times[-BOARD:] for times in self.lap_times],
            "best": [min(times, default=None) for times in self.lap_times],
        }
        if self.who in BY_CAMERA:
            picture["off"] = round(100 * numbers.pop(0), 1)  # cm
        if self.who == "finding":
            own = [numbers[i : i + 5] for i in range(0, len(numbers), 5)]
            # By their place on its map, so that the page can tell which is which.
            picture["map"] = {
                i: [round(v, 3) for v in gate[:4]] for i, gate in enumerate(own) if gate[4]
            }
        return picture

    def beliefs(self) -> list[Tensor]:
        """How far the first drone is from where it thinks it is, in metres. If it makes its own map,
        also that map: x, y, z, heading, and whether it is sure of the gate."""
        sight, mine = self.pilot.sight, self.race.mine
        f, believed = sight.filter, sight.filter.position[0]
        parts = []
        if self.who == "finding":
            own = torch.cat((f.middles[0], f.headings[0, :, None]), -1)
            firm = f.firm[0].clone()
            used = mine.middles[0, : int(mine.count[0])]
            shown = torch.zeros_like(own)
            shown[firm], believed = laid_over(own[firm], used, believed)
            parts.append(torch.cat((shown, firm[:, None]), -1))
        return [(believed - sight.truth[0][0]).norm()[None], *parts]


def record(path: Path, flight: Flight, seconds: float) -> None:
    pictures, laps = [], None
    for _ in range(int(seconds / flight.picture_s)):
        flight.advance()
        picture = flight.picture()
        if picture["laps"] == laps:  # the page keeps the last ones it was sent
            del picture["laps"], picture["best"]
        else:
            laps = picture["laps"]
        pictures.append(picture)
    data = json.dumps({"setup": flight.setup(), "pictures": pictures}, separators=(",", ":"))
    path.write_text(with_model(PAGE).replace("/*RECORDING*/ null", data))


def with_model(page: Path) -> str:
    """A page that carries the model of the drone, so that it works as a file by itself."""
    model = "data:model/gltf-binary;base64," + b64encode(MODEL.read_bytes()).decode()
    return page.read_text().replace("/*MODEL*/ null", json.dumps(model))


def serve(flight: Flight, port: int) -> None:
    feed = None
    if DETECTOR.exists() and torch.cuda.is_available():
        from .feed import Feed, packed

        feed = Feed(DETECTOR)
    print("Getting ready, which can take a minute...", flush=True)
    for _ in range(5):
        flight.advance()
    latest = {"id": 0, "text": "", "watching": 0}  # and how many pages are open
    changed = threading.Condition()
    # Setting up a pilot records what the GPU does, and anything else asked of it meanwhile breaks
    # that. So whoever draws a camera picture or sets up a pilot holds this.
    alone = threading.Lock()

    def look() -> tuple[bytes, str]:
        eyes = flight.pilot.sight.eyes if flight.who in BY_CAMERA else None
        if eyes and eyes.latest:  # the very picture it is flying on
            return packed(*eyes.latest)
        return feed.picture(flight.race, flight.track)

    def fly() -> None:
        due = time.perf_counter()
        while True:
            with changed:
                if not latest["watching"]:  # rest, and leave the GPU to others
                    changed.wait_for(lambda: latest["watching"])
                    due = time.perf_counter()
            if flight.want != flight.now:
                with alone:
                    flight.advance()
            else:
                flight.advance()
            text = json.dumps(flight.picture(), separators=(",", ":"))
            with changed:
                latest.update(id=latest["id"] + 1, text=text)
                changed.notify_all()
            due += flight.picture_s
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.5:
                due = time.perf_counter()  # too far behind to catch up: run slow instead

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def reply(self, kind: str, body: bytes, status: int = 200, corners: str = "") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            if corners:
                self.send_header("X-Corners", corners)
            try:
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                pass  # the page was closed

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.reply("text/html; charset=utf-8", PAGE.read_bytes())
            elif path == "/air65.glb":
                self.reply("model/gltf-binary", MODEL.read_bytes())
            elif path == "/setup":
                self.reply(
                    "application/json",
                    json.dumps(flight.setup() | {"video": feed is not None}).encode(),
                )
            elif path == "/camera" and feed:
                if not alone.acquire(timeout=5.0):
                    self.reply("text/plain", b"getting ready", 503)
                    return
                try:
                    picture, corners = look()
                finally:
                    alone.release()
                self.reply("application/octet-stream", picture, corners=corners)
            elif path == "/live":
                self.live()
            else:
                self.reply("text/plain", b"not found", 404)

        def do_POST(self) -> None:
            url = urlparse(self.path)
            track, who, real = flight.want
            if url.path == "/pilot" and (
                url.query == "script" or (url.query in POLICIES and can_fly(url.query))
            ):
                flight.want = (track, url.query, real)
            elif url.path == "/conditions":
                flight.want = (track, who, url.query == "real")
            elif url.path == "/track":
                track = 0 if url.query == "oval" else track % (len(flight.tracks) - 1) + 1
                flight.want = (track, who, real)
            if url.path in ("/pilot", "/conditions", "/track"):
                self.reply("text/plain", b"ok")
                return
            try:
                speed = float(parse_qs(url.query)["mps"][0])
            except (KeyError, ValueError):
                speed = math.nan
            if url.path != "/speed" or not math.isfinite(speed):
                self.reply("text/plain", b"bad request", 400)
                return
            flight.speed = min(max(speed, SPEEDS[0]), SPEEDS[1])
            self.reply("text/plain", b"ok")

        def live(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            with changed:
                latest["watching"] += 1
                changed.notify_all()
            try:
                while True:
                    with changed:
                        changed.wait_for(lambda seen=seen: latest["id"] != seen)
                        seen, text = latest["id"], latest["text"]
                    self.wfile.write(f"data: {text}\n\n".encode())
            except OSError:
                pass  # the page was closed
            finally:
                with changed:
                    latest["watching"] -= 1

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True

    def fly_or_stop() -> None:
        try:
            fly()
        except Exception:  # without this the page would just stand still
            traceback.print_exc()
            server.shutdown()

    threading.Thread(target=fly_or_stop, daemon=True).start()
    print(f"Flying at http://localhost:{port}  (Ctrl+C stops it)", flush=True)
    server.serve_forever()
    raise SystemExit("The flight stopped because of the error above.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--drones", type=int, default=12)
    parser.add_argument("--speed", type=float, default=3.5, help="m/s, for the script")
    parser.add_argument(
        "--room", type=float, nargs=3, metavar=("LENGTH", "WIDTH", "CEILING"), help="metres"
    )
    parser.add_argument("--gate", type=float, default=Room().gate_opening_m, help="opening, m")
    parser.add_argument("--pilot", choices=[*POLICIES, "script"])
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--random", action="store_true", help="start on a random track")
    parser.add_argument("--seed", type=int, default=0, help="which random tracks")
    parser.add_argument("--record", type=Path, help="write a replay to this HTML file and stop")
    parser.add_argument("--seconds", type=float, default=20.0, help="length of the recording")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    room = Room()
    if args.room:  # in a small one the gates have to stand nearer the walls
        room = Room(*args.room, clearance_m=min(room.clearance_m, 0.2 * min(args.room[:2])))
    room = room.with_gates(args.gate)
    tracks = random_tracks(room, 200, seed=args.seed, oval_share=0.0)
    pilot = args.pilot or ("finding" if can_fly("finding") else "real")
    want = (1 if args.random else 0, pilot, not args.exact)
    flight = Flight(args.drones, args.speed, tracks, want)
    if args.record:
        record(args.record, flight, args.seconds)
        return
    with contextlib.suppress(KeyboardInterrupt):
        serve(flight, args.port)


if __name__ == "__main__":
    main()
