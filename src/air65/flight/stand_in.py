"""A simulated Air65 that remote.py flies as if it were a real one.

It has everything a real one has between the computer and the propellers: pictures that arrive late,
the rules by which the sending process starts and stops motors, sticks squeezed into CRSF's
channels, Betaflight's switches and BETAFPV's tune, and a battery voltage in steps of 0.1 V. Its
clock only moves when the pilot waits, so a slow computer flies it just as well.

Its camera has a clock of its own, so a picture is taken somewhere between two radio frames.

It is kinder than a real one in this: every picture comes, and always after the same time; the drone
says everything about itself five times a second; and its link and its battery never fail.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import torch

from air65.hardware import betaflight, crsf
from air65.hardware.betaflight import CENTRED, Sticks
from air65.hardware.radio import (
    GOODBYE_S,
    Heard,
    Order,
    Phase,
    StoppedByHandError,
    Transmitter,
    hear,
    never,
)
from air65.hardware.rates import as_flown
from air65.hardware.receiver import Picture, Sighting
from air65.navigation.eyes import PICTURES_HZ, Draw, JointEyes, filmed, taken_before
from air65.physics import quat
from air65.physics.params import AIR65, FACTORY_TUNE, Drone
from air65.physics.sim import Sim
from air65.pilots.real import REAL, assorted
from air65.tracks.circuit_race import CircuitRace

SAYS_EVERY = 20  # frames between two words from the drone
USUAL = replace(AIR65, controller=FACTORY_TUNE)


class SimulatedAir65:
    """`race` is what the pilot was told. The drone stands a little beside where it says."""

    kind = "stand-in"

    def __init__(
        self,
        race: CircuitRace,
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
        self.race = CircuitRace(sim, race.circuits, patience_s=math.inf)
        self.eyes = JointEyes(self.race, seed, drawn, like_that)
        self.draw, self.everyone = draw, everyone
        self.pictures_hz = PICTURES_HZ if draw else None
        self.video_late, self.sticks_late = video_late, sticks_late
        self.late_s = self.stamped_late_s = video_late * sim.stick_dt
        self.board = betaflight.Receiver()
        self.has_computers_rates = has_computers_rates
        self.on_the_way = [betaflight.channels(CENTRED, armed=False)] * (sticks_late + 1)
        self.frames = 0
        self.arriving: list[tuple[int, Picture | Sighting]] = []
        self.sender, self.order, self.said = Transmitter(0.0), Order(), Heard(Phase.SAFE)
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
        return replace(self.said, phase=self.sender.phase)

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        self._ask(Order(self.now(), fly=True))
        while self.sender.phase in (Phase.SAFE, Phase.ARMING):
            if asked_to_stop():
                raise StoppedByHandError
            self._step()
            self._ask(Order(self.now(), fly=True))
        if self.sender.phase is not Phase.FLYING:
            raise ConnectionError("the radio has stopped working")
        if not self.board.armed:
            raise ConnectionError("the drone didn't start its motors")
        self._say()

    def send(self, sticks: Sticks) -> None:
        self._ask(Order(self.now(), self.sender.phase is not Phase.SAFE, sticks=sticks))

    def stop(self) -> None:
        self._ask(Order(self.now(), stop=True))
        self.wait_until(self.now() + GOODBYE_S)

    # What happens in the meantime.

    def _ask(self, order: Order) -> None:
        """What the sending process makes of this goes on its way."""
        self.order = order
        self.on_the_way[0] = self.sender.channels(self.now(), order)

    @torch.no_grad()
    def _step(self) -> None:
        self._ask(self.order)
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
        if self.sender.phase is Phase.SAFE:
            # Its electronics empty a battery on the ground too, and nobody can swap this one. So
            # it has a full one until it is started, however long it was waited for.
            sim.charge.fill_(1.0)
        self.frames += 1
        if self.frames % SAYS_EVERY == 0:
            self._say()

    def _picture(self) -> Picture | Sighting:
        sim, before_s = self.race.sim, taken_before(self.frames) * self.race.sim.stick_dt
        taken = self.now() - before_s
        place = sim.position - sim.velocity * before_s
        attitude = quat.integrate(sim.attitude, -sim.rate, before_s)
        state = place, attitude, sim.velocity.clone(), sim.rate.clone()
        found = self.eyes.picture(state, self.everyone)
        if self.draw and self.eyes.latest:
            pixels = self.eyes.latest[0]  # (3, HEIGHT, WIDTH), 0 to 1
            whole = (pixels * 255).round().byte().permute(1, 2, 0)
            return Picture(taken, whole.cpu().numpy())
        return Sighting(taken, found)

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
            phase=self.sender.phase,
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
