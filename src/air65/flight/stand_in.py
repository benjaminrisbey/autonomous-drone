"""A simulated Air65 that remote.py flies as if it were a real one.

It has everything a real one has between the computer and the propellers: pictures that arrive late,
sticks squeezed into CRSF's channels, Betaflight's switches and BETAFPV's tune, and a battery
voltage in steps of 0.1 V. Its clock only moves when the pilot waits, so a slow computer flies it
just as well.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import torch

from air65.hardware import betaflight, crsf
from air65.hardware.betaflight import CENTRED, Sticks
from air65.hardware.radio import Heard, Phase, StoppedByHandError, hear, never
from air65.hardware.rates import as_flown
from air65.hardware.receiver import Picture, Sighting
from air65.navigation.eyes import PICTURES_HZ, Draw, GateEyes, filmed
from air65.navigation.joint_sight import JointEyes
from air65.physics import quat
from air65.physics.params import AIR65, FACTORY_TUNE, Drone
from air65.physics.sim import Sim
from air65.pilots.real import REAL, assorted
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Room, Tracks, random_tracks
from air65.tracks.race import Race

SAYS_EVERY = 20  # frames between two words from the drone
USUAL = replace(AIR65, controller=FACTORY_TUNE)


def practice_track(number: int, device: str) -> Tracks:
    """A random track of gates."""
    two = random_tracks(Room(), 2, 1000 + number, device)  # the first is always the oval
    return two.pick(torch.tensor([1], device=device))


class SimulatedAir65:
    """`race` is what the pilot was told. The drone stands a little beside where it says."""

    kind = "stand-in"

    def __init__(
        self,
        race: Race | CircuitRace,
        seed: int = 0,
        draw: bool = False,  # pictures for the detector, or else a stand-in finds things
        video_late: int = 4,  # frames
        sticks_late: int = 1,
        off_m: float = 0.03,  # typical error in where it was put down, each way
        off_deg: float = 2.0,
        has_computers_rates: bool = True,  # else an Air65 II Racing's own, whatever is asked
        drone: Drone[float] = USUAL,  # and it is a little unlike this one
        camera_deg: float = REAL.camera_deg,
    ) -> None:
        told = race.sim
        random = torch.Generator().manual_seed(seed)
        off = torch.randn(3, generator=random).to(told.position)
        sim = Sim(assorted(drone, 1, seed), 1, device=told.device)
        flat = torch.tensor([1.0, 1.0, 0.0]).to(off)
        turn = math.radians(off_deg) * off * (1 - flat)
        sim.reset(
            position=told.position + off_m * off * flat,
            attitude=quat.integrate(told.attitude, turn[None], 1.0),
        )
        drawn = Draw.ALL if draw else Draw.NONE
        everyone = torch.ones(1, dtype=torch.bool, device=sim.device)
        like_that = replace(REAL, camera_deg=camera_deg)
        if isinstance(race, CircuitRace):
            self.race = CircuitRace(sim, race.circuits, patience_s=math.inf)
            self.eyes = JointEyes(self.race, seed, drawn, like_that)
        else:
            self.race = Race(sim, race.tracks, patience_s=math.inf)
            first = torch.zeros(1, dtype=torch.long, device=sim.device)
            self.race.begin(everyone, first, torch.zeros(1).to(off))
            self.race.next_gate = race.next_gate.clone()
            self.eyes = GateEyes(self.race, seed, drawn, like_that)
        self.draw, self.everyone = draw, everyone
        self.pictures_hz = PICTURES_HZ if draw else None
        self.video_late, self.sticks_late = video_late, sticks_late
        self.late_s = self.stamped_late_s = video_late * sim.stick_dt
        self.board = betaflight.Receiver()
        self.has_computers_rates = has_computers_rates
        self.on_the_way = [betaflight.channels(CENTRED, armed=False)] * (sticks_late + 1)
        self.frames = 0
        self.arriving: list[tuple[int, Picture | Sighting]] = []
        self.phase, self.said = Phase.SAFE, Heard(Phase.SAFE)
        self.crashed_into_something = False

    def warm_up(self) -> None:
        """Takes some seconds, and makes it fly in less than real time."""
        if not self.race.sim.position.is_cuda:
            self.race.sim.compile()

    # What Aircraft asks for.

    def now(self) -> float:
        return self.frames * self.race.sim.stick_dt

    def wait_until(self, moment: float) -> None:
        while self.now() < moment - 1e-6:
            self._step()

    def pictures(self) -> list[Picture | Sighting]:
        here = [p for at, p in self.arriving if at <= self.frames]
        self.arriving = [(at, p) for at, p in self.arriving if at > self.frames]
        return here

    def heard(self) -> Heard:
        return self.said

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        # What radio.py does: the arm switch is seen off, then on, before the throttle moves.
        self.wait_until(self.now() + 0.5)
        self.phase = Phase.ARMING
        self.send(CENTRED)
        self.wait_until(self.now() + 0.5)
        if asked_to_stop():
            raise StoppedByHandError
        self.phase = Phase.FLYING
        if not self.board.armed:
            raise ConnectionError("the drone didn't start its motors")
        self._say()

    def send(self, sticks: Sticks) -> None:
        if self.phase in (Phase.ARMING, Phase.FLYING):
            self.on_the_way[0] = betaflight.channels(sticks, armed=True)

    def stop(self) -> None:
        self.phase = Phase.STOPPED
        self.on_the_way[0] = betaflight.channels(CENTRED, armed=False)
        self.wait_until(self.now() + 1.0)

    # What happens in the meantime.

    @torch.no_grad()
    def _step(self) -> None:
        self.board.take(self.on_the_way[-1])
        self.on_the_way = [self.on_the_way[0], *self.on_the_way[:-1]]
        sim = self.race.sim
        sticks = self.board.sticks if self.board.armed else CENTRED
        sticks = as_flown(sticks, self.board.rate_profile if self.has_computers_rates else 0)
        if filmed(self.frames):
            self.arriving.append((self.frames + self.video_late, self._picture()))
        self.crashed_into_something |= bool(
            self.race.step(torch.tensor([sticks]).to(sim.position)).crashed
        )
        if self.phase == Phase.SAFE:
            # Its electronics empty a battery on the ground too, and nobody can swap this one. So
            # it has a full one until it is started, however long it was waited for.
            sim.charge.fill_(1.0)
        self.frames += 1
        if self.frames % SAYS_EVERY == 0:
            self._say()

    def _picture(self) -> Picture | Sighting:
        sim = self.race.sim
        state = sim.position.clone(), sim.attitude.clone(), sim.velocity.clone(), sim.rate.clone()
        found = self.eyes.picture(state, self.everyone)
        if self.draw and self.eyes.latest:
            pixels = self.eyes.latest[0]  # (3, HEIGHT, WIDTH), 0 to 1
            whole = (pixels * 255).round().byte().permute(1, 2, 0)
            return Picture(self.now(), whole.cpu().numpy())
        return Sighting(self.now(), found)

    def _say(self) -> None:
        """Its telemetry, by way of the same bytes a real one would send."""
        sim, now = self.race.sim, self.now()
        volts = round(10 * sim.voltage.item())
        kind, payload = next(
            crsf.Reader().feed(crsf.frame(crsf.BATTERY, volts.to_bytes(2, "big") + bytes(6)))
        )
        up = sim.position.new_tensor([[0.0, 0.0, -1.0]])
        level = -quat.rotate(sim.attitude, up)[0, 2].item()
        said = Heard(
            phase=self.phase,
            link=100.0,
            link_at=now,
            tilt=math.acos(max(-1.0, min(1.0, level))),
            tilt_at=now,
            armed=self.board.armed,
            acro=self.board.acro,
            mode_at=now,
        )
        self.said = hear(said, crsf.telemetry(kind, payload), now)

    def truth(self) -> str:
        """How the flight really went."""
        end = "It hit something or landed." if self.crashed_into_something else "It is in the air."
        return f"In truth it flew through {self.race.gates_passed.item()} gates. {end}"
