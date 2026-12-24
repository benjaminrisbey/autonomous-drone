"""The flights that solo.py shows: a few drones on one track, flown by a policy or a script."""

import argparse
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from air65.navigation.eyes import Draw
from air65.navigation.landing import gentle
from air65.navigation.mapping import LOOP_PATIENCE_S
from air65.navigation.sight import GateSight, SeeingPilot, wanted_by
from air65.paths import SAVED
from air65.physics.fast import FastSim
from air65.physics.params import AIR65, Drone, Value
from air65.physics.sim import Sim
from air65.pilots.pilot import ScriptedPilot
from air65.pilots.policy import Policy
from air65.pilots.real import EXACT, REAL, GateLink, LearnedPilot, assorted
from air65.tracks.course import Room, Tracks, random_tracks
from air65.tracks.race import PATIENCE_S, Race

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
BOARD = 10  # how many of a drone's latest laps are in a picture
AGAIN_S, LANDED_S = 2.0, 8.0  # how long a drone lies there after a crash, and stands after landing
# What a drone is doing, by its place here, and what a picture tells about each drone, in order.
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
    "last",  # s, its latest lap, or nan
    *("rear right", "front right", "rear left", "front left"),  # motor commands, 0 to 1
)
SAME_GATE_M = 1.5  # a gate on its map this near to a real one is meant to be that one


class Want(NamedTuple):
    """What to watch."""

    track: int  # the oval is 0
    who: str  # one of POLICIES, or the script
    real: bool  # with real-life delays, errors and differences


type Gate = tuple[list[float], float]  # middle and heading


@dataclass(frozen=True)
class Setup:
    """What stays the same until something else is chosen."""

    now: Want
    gates: list[Gate]
    opening_m: float
    board_m: float
    picture_s: float  # from one picture to the next
    laps: int | None  # to fly before landing


@dataclass(frozen=True)
class Picture:
    """Where the drones are, and how they do."""

    poses: np.ndarray  # (n, 7): position and attitude
    state: np.ndarray  # (n, STATE)
    laps: list[list[float]]  # the latest of each drone, s
    best: list[float | None]
    off_cm: float | None  # by camera: how far the first drone is from where it thinks it is
    own_map: list[Gate]  # the gates it has found, if it has to find them

    def column(self, name: str) -> np.ndarray:
        return self.state[:, STATE.index(name)]

    def of(self, drone: int) -> dict[str, float]:
        return dict(zip(STATE, self.state[drone].tolist(), strict=True))


def laid_over(own: Tensor, gates: Tensor, *more: Tensor) -> tuple[Tensor, ...]:
    """A drone's own map (g, 4: x, y, z, heading), moved as one piece so that it fits the gates
    (k, 3) best, and any other places (3,) moved along with it.

    A map the drone made has its own zero and its own north, which drift a little. That does no
    harm, since it flies by where things are from itself, but drawn as they are, all gates would
    slide about together. What is left after this is how well it knows the gates."""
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


def fetched(parts: list[Tensor]) -> list[np.ndarray]:
    """All of them at once from the GPU, because every trip there takes a while."""
    numbers = torch.cat([part.float().flatten() for part in parts]).cpu().numpy()
    ends = np.cumsum([part.numel() for part in parts])[:-1]
    return [
        some.reshape(part.shape) for some, part in zip(np.split(numbers, ends), parts, strict=True)
    ]


def can_fly(who: str) -> bool:
    return POLICIES[who].exists() and (who not in BY_CAMERA or torch.cuda.is_available())


class Flight:
    """The drones being watched, all on the same track."""

    def __init__(self, drones: int, speed: float, tracks: Tracks, want: Want) -> None:
        self.tracks, self.drones, self.speed = tracks, drones, speed
        self.want = want  # what was asked for last
        # The race and pilot for each way of flying by camera: slow to make, so made once.
        self.by_camera: dict[tuple[str, bool], tuple[Race, SeeingPilot[GateSight]]] = {}
        self.set_up()

    @property
    def picture_s(self) -> float:
        """The time from one picture to the next."""
        return SHOW_EVERY * self.sim.stick_dt

    @property
    def seeing(self) -> SeeingPilot[GateSight] | None:
        """The pilot, if it flies by camera."""
        return self.pilot if isinstance(self.pilot, SeeingPilot) else None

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

    def drone(self) -> Drone[Value]:
        return assorted(AIR65, self.drones, seed=1) if self.real else AIR65

    def see(self) -> None:
        """Sets up flying by camera. The filter is too slow for real time without the GPU."""
        self.start = self.start.cuda()
        if (self.who, self.real) not in self.by_camera:
            finding = self.who == "finding"
            t = self.tracks
            tracks = Tracks(t.room, t.middles.cuda(), t.headings.cuda(), t.count.cuda())
            sim = FastSim(self.drone(), self.drones)
            race = Race(sim, tracks, patience_s=LOOP_PATIENCE_S if finding else PATIENCE_S)
            policy = Policy.load(POLICIES[self.who])
            history, ahead = wanted_by(policy)
            sight = GateSight(
                race,
                history,
                REAL if self.real else EXACT,
                draw=Draw.FIRST,
                find_gates=finding,
                loop=finding,
                looks_ahead=ahead,
            )
            pilot = SeeingPilot(sight, policy, LAPS)
            self.by_camera[self.who, self.real] = race, pilot
            pilot.warm_up()
        self.race, self.pilot = self.by_camera[self.who, self.real]
        self.sim = self.race.sim

    def know(self) -> None:
        """Sets up flying with everything known."""
        self.sim = Sim(self.drone(), self.drones)
        self.race = Race(self.sim, self.tracks)
        if self.who == "script":
            self.pilot = ScriptedPilot(self.sim, self.race.mine, self.start, self.speed)
        else:
            policy, conditions = Policy.load(POLICIES[self.who]), REAL if self.real else EXACT
            self.pilot = LearnedPilot(self.race, policy, conditions, link=GateLink)

    def restart(self, mask: torch.Tensor) -> None:
        for i in mask.nonzero()[:, 0].tolist():
            self.lap_times[i] = []
        self.race.start_on_floor(mask, torch.full_like(self.race.next_gate, self.track), self.start)
        if isinstance(self.pilot, ScriptedPilot):
            self.pilot.restart(mask)
        else:
            self.pilot.forget(mask)

    def advance(self) -> None:
        if self.want != self.now:
            self.set_up()
        if isinstance(self.pilot, ScriptedPilot):
            self.pilot.speed = self.speed
        for _ in range(SHOW_EVERY):
            sticks, s = self.pilot.sticks(), self.sim
            before = s.position.clone(), s.velocity.clone(), s.attitude.clone(), s.crashed.clone()
            done = self.race.step(sticks).done
            if seeing := self.seeing:
                new = s.crashed & ~before[3] & seeing.lander.down
                self.landed = (self.landed & s.crashed) | (new & gentle(*before[:3]))
        # Start again a while after a crash or a landing, or with a fresh battery when it runs low.
        self.down_since = torch.where(done, self.down_since + self.picture_s, 0.0)
        again = self.down_since > torch.where(self.landed, LANDED_S, AGAIN_S)
        if again.any():
            self.restart(again)

    def setup(self) -> Setup:
        track, tracks = self.track, self.race.tracks
        room, used = tracks.room, tracks.count[track]
        middles = tracks.middles[track, :used].tolist()
        headings = tracks.headings[track, :used].tolist()
        return Setup(
            self.now,
            list(zip(middles, headings, strict=True)),
            room.gate_opening_m,
            room.gate_board_m,
            self.picture_s,
            LAPS if self.who in BY_CAMERA else None,
        )

    def progress(self) -> tuple[Tensor, Tensor, Tensor]:
        """For each drone: what it is doing, how many laps it has finished, and how many gates it
        has passed since."""
        s, race = self.sim, self.race
        passed, count = race.gates_passed, race.mine.count
        phase = torch.full_like(passed, RACE)
        seeing = self.seeing
        # Only a pilot that has to find the gates has an explorer.
        explorer = seeing.sight.explorer if seeing else None
        if seeing and explorer:  # its fast laps are counted from the end of the slow one
            sight = seeing.sight
            racing = explorer.done & ~sight.fresh
            looking = sight.fresh | ((explorer.count == 0) & (explorer.target < 0))
            phase = torch.where(racing, RACE, torch.where(looking, LOOK, SLOW))
            passed, count = sight.passed * racing, explorer.count.clamp(min=1)
        since = (passed - 1).clamp(min=0)
        laps, part = since // count, since % count
        if explorer:
            part = torch.where(phase == SLOW, explorer.count, part)
        if seeing:
            phase = torch.where(seeing.lander.down, LANDING, phase)
        phase = torch.where(s.crashed, torch.where(self.landed, LANDED, CRASHED), phase)
        return phase, laps, part

    def picture(self) -> Picture:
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
        parts = [torch.cat((s.position, s.attitude), -1), state]
        if seeing := self.seeing:
            parts += self.beliefs(seeing)
        poses, state, *beliefs = fetched(parts)
        for times, now in zip(self.lap_times, state, strict=True):
            if now[STATE.index("laps")] > len(times):
                times.append(float(now[STATE.index("last")]))
        # A lap is without a time if it had the number of gates wrong.
        timed = [[t for t in times if not math.isnan(t)] for times in self.lap_times]
        found = beliefs[1].tolist() if self.who == "finding" else []
        return Picture(
            poses,
            state,
            laps=[times[-BOARD:] for times in timed],
            best=[min(times, default=None) for times in timed],
            off_cm=100 * float(beliefs[0]) if beliefs else None,
            own_map=[(gate[:3], gate[3]) for gate in found if gate[4]],
        )

    def beliefs(self, pilot: SeeingPilot[GateSight]) -> list[Tensor]:
        """How far the first drone is from where it thinks it is, in metres. If it makes its own
        map, also that map: x, y, z, heading, and whether it is sure of the gate."""
        sight, mine = pilot.sight, self.race.mine
        f, believed = sight.filter, sight.filter.position[0]
        parts = []
        if self.who == "finding":
            own = torch.cat((f.middles[0], f.headings[0, :, None]), -1)
            firm = f.firm[0].clone()
            used = mine.middles[0, : int(mine.count[0])]
            shown = torch.zeros_like(own)
            shown[firm], believed = laid_over(own[firm], used, believed)
            parts.append(torch.cat((shown, firm[:, None]), -1))
        return [(believed - sight.truth[0][0]).norm(), *parts]


def add_options(parser: argparse.ArgumentParser) -> None:
    """What can be chosen about a flight, for flight_from()."""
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


def flight_from(args: argparse.Namespace) -> Flight:
    room = Room()
    if args.room:  # in a small one the gates have to stand nearer the walls
        room = Room(*args.room, clearance_m=min(room.clearance_m, 0.2 * min(args.room[:2])))
    room = room.with_gates(args.gate)
    tracks = random_tracks(room, 200, seed=args.seed, oval_share=0.0)
    pilot = args.pilot or ("finding" if can_fly("finding") else "real")
    want = Want(1 if args.random else 0, pilot, not args.exact)
    return Flight(args.drones, args.speed, tracks, want)
