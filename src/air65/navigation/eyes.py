"""The camera of each drone, and what the detector finds in its pictures.

Drawing all the pictures for 1,000 drones would take over an hour. So there is also a stand-in for
the detector: it works out where the corners are, and then misses, shifts and invents as many as the
real one was measured to.
"""

from abc import ABC, abstractmethod
from dataclasses import replace
from enum import Enum
from fractions import Fraction
from pathlib import Path
from typing import ClassVar, overload, override

import torch
from torch import Tensor

from air65.paths import DETECTOR
from air65.physics.sim import STICK_HZ
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Tracks
from air65.tracks.race import Race
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import Detector, Found, corners_in
from air65.vision.pipework import Pipework
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.render import Renderer, Scene, find_corners, random_scenes
from air65.vision.video import Settings, analog

PICTURES_HZ = 60  # that the camera takes
_OF_FRAMES = Fraction(PICTURES_HZ, round(STICK_HZ))  # the radio's, of which it has fewer: 3 for 5
READOUT_S = 0.009
ORANGE = (1.0, 0.18, 0.02)

# The trained detector, measured on 3,840 pictures with a fairly good link and orange gates: by how
# large the opening looks in pixels, the share of corners found, and the typical error of a corner
# and of the way to the gate's middle, in pixels. detector_figures.py measures them.
SIZES = (2.0, 5.0, 7.5, 11.0, 19.0, 37.0, 75.0, 200.0)
FOUND = (0.10, 0.66, 0.84, 0.935, 0.963, 0.97, 0.977, 0.87)
OFF = (1.40, 0.72, 0.51, 0.39, 0.35, 0.38, 0.42, 0.63)
OFF_MIDDLE = (1.4, 1.1, 0.9, 0.8, 0.9, 1.3, 2.0, 6.4)
WILD = 0.08  # share of errors that are five times as large
DRAWN_BADNESS = 0.15  # of the radio link, in pictures that are drawn
INVENTED = 0.21  # answers in each picture that belong to nothing
UNSEEABLE = 0.015  # gates that it hardly ever finds, such as those in front of an orange wall


type State = tuple[Tensor, Tensor, Tensor, Tensor]  # position, attitude, velocity and rate


class Draw(Enum):
    """Which pictures are really drawn, for the real detector. The rest are left to the stand-in."""

    NONE = "none"
    FIRST = "the first drone's"
    ALL = "all"


@overload
def filmed(frame: int) -> bool: ...
@overload
def filmed(frame: Tensor) -> Tensor: ...
def filmed(frame: int | Tensor) -> bool | Tensor:
    """Whether the camera takes a picture in this frame of the radio's. Its 60 pictures are spread
    over 100 frames as evenly as that goes, and no two frames in a row are without one."""
    pictures, frames = _OF_FRAMES.as_integer_ratio()
    return pictures * frame % frames < pictures


def with_orange_gates(scene: Scene) -> Scene:
    """The same rooms, with the gates in a plain colour that stands out."""
    paint = scene.gate_colours.clone()
    paint[:, 0] = torch.tensor(ORANGE)
    return replace(scene, gate_colours=paint, gate_stripe=torch.zeros_like(scene.gate_stripe))


def between(x: Tensor, xs: tuple[float, ...], ys: tuple[float, ...]) -> Tensor:
    """Straight lines between the points of a table."""
    a, b = (torch.tensor(v, device=x.device, dtype=x.dtype) for v in (xs, ys))
    i = torch.searchsorted(a, x.contiguous()).clamp(1, len(a) - 1)
    share = ((x - a[i - 1]) / (a[i] - a[i - 1])).clamp(0, 1)
    return b[i - 1] + (b[i] - b[i - 1]) * share


class Eyes[R: (Race, CircuitRace)](ABC):
    """Takes 60 pictures a second from each drone and says what was found in them, late.

    What there is to see depends on the kind of race. A subclass says which detector looks, with
    detector_path, and what stands there, with _prepare(), _gates() and _guess().
    """

    detector_path: ClassVar[Path]

    def __init__(
        self, race: R, seed: int, draw: Draw = Draw.NONE, conditions: Conditions = REAL
    ) -> None:
        self.race, sim = race, race.sim
        n, device = sim.n, sim.device
        self.random = torch.Generator(device=device).manual_seed(seed + 1)
        self.kept: Tensor | None = None  # (n, frames, 13), newest first
        self.frames = conditions.video_frames[1] + 4  # enough for the latest picture

        def near(middle: float, error: float) -> Tensor:
            wrong = 2 * torch.rand(n, generator=self.random, device=device) - 1
            return middle + error * wrong

        # The filter believes in a plain Lens; a real one is measured with small errors.
        self.lens = Lens(
            near(160, 1.6),
            near(0, 0.005),
            near(WIDTH / 2, 1),
            near(HEIGHT / 2, 1),
            near(conditions.camera_deg, conditions.camera_off_deg),
        )
        self.readout = near(READOUT_S, 0.002)
        self.scene: Scene | RealScene = self._made_up()
        self.edges = torch.tensor([float(WIDTH), float(HEIGHT)], device=device)
        self._prepare()
        self.draw = Draw(draw)
        # The first drone's last drawn picture and what was found in it.
        self.latest: tuple[Tensor, Found] | None = None
        if self.draw is not Draw.NONE:
            alone = n == 1 or self.draw is Draw.FIRST
            self.settings = Settings.random(n, self.random)
            self.detector = Detector.load(self.detector_path).to(device)
            if alone:
                self.detector = torch.compile(self.detector)
            self.renderer = Renderer()
            self.at_once = 1 if alone else 16  # always as many: it is compiled

    def _made_up(self) -> Scene:
        """A room for each drone."""
        sim = self.race.sim
        return random_scenes(sim.n, self.race.room, self.random, testing=True)

    def move_to(self, rooms: RealRooms) -> None:
        """Puts what they fly round in real rooms, in the middle of where the photo was taken."""
        self.scene = rooms.around(torch.zeros_like(self.race.sim.position), self.random)

    @abstractmethod
    def _prepare(self) -> None:
        """Sets up what there is to see in the rooms, and the stand-in for the detector."""

    @abstractmethod
    def _gates(self) -> Tracks | Pipework:
        """What stands round each drone, for the renderer."""

    @abstractmethod
    def _guess(self, view: View) -> Found:
        """What the detector might find in these pictures, without drawing them."""

    def then(self, delay: Tensor, fresh: Tensor) -> State:
        """Position, attitude, velocity and rate `delay` frames ago, also keeping today's."""
        sim = self.race.sim
        now = torch.cat((sim.position, sim.attitude, sim.velocity, sim.rate), -1)[:, None]
        if self.kept is None:
            self.kept = now.expand(-1, self.frames, -1).clone()
        older = torch.where(fresh[:, None, None], now, self.kept[:, :-1])
        self.kept = torch.cat((now, older), 1)
        old = self.kept.gather(1, delay[:, None, None].expand(-1, 1, 13))[:, 0]
        return old[:, :3], old[:, 3:7], old[:, 7:10], old[:, 10:]

    @torch.no_grad()
    def picture(self, state: State, mask: Tensor) -> Found:
        """What is found in a picture taken from this state, for the drones in `mask`."""
        view = View(*state, self.readout)
        if self.draw is Draw.ALL:
            return self._drawn(view, mask)
        found = self._guess(view)
        if self.draw is Draw.FIRST and mask[0]:
            only = torch.zeros_like(mask)
            only[0] = True
            drawn = self._drawn(view, only, found.sure.shape[1])
            for name in ("spot", "middle", "sure"):
                getattr(found, name)[0] = getattr(drawn, name)[0]
        return found

    def _drawn(self, view: View, mask: Tensor, most: int = 32) -> Found:
        n, device = len(mask), mask.device
        spot, middle = (torch.zeros(n, most, 2, device=device) for _ in range(2))
        sure = torch.zeros(n, most, device=device)
        exposure = torch.full((n,), 0.004, device=device)
        # Of many, those on the floor need none. One alone may be the stand-in, which still films there.
        down = self.race.sim.crashed & (n > 1)
        wanted = (mask & ~down).nonzero()[:, 0]
        if not len(wanted):
            return Found(spot, middle, sure)
        spare = -len(wanted) % self.at_once
        for some in torch.cat((wanted, wanted[:1].expand(spare))).split(self.at_once):
            light = self.renderer.draw(
                self.scene.pick(some),
                self._gates().pick(some),
                view.pick(some),
                self.lens.pick(some),
                exposure[some],
                self.random,
            )
            video = analog(light, self.random, DRAWN_BADNESS, self.settings.pick(some))
            found = corners_in(self.detector(video), most)
            self.latest = video[0], Found(found.spot[0], found.middle[0], found.sure[0])
            spot[some], middle[some], sure[some] = found.spot, found.middle, found.sure
        return Found(spot, middle, sure)


class GateEyes(Eyes[Race]):
    """Finds the corners of gates in 60 pictures a second."""

    detector_path = DETECTOR

    @override
    def _made_up(self) -> Scene:
        return with_orange_gates(super()._made_up())  # the numbers above are for those

    @override
    def _prepare(self) -> None:
        gates = self.race.mine.headings
        self.hard = torch.rand(gates.shape, generator=self.random, device=gates.device)
        self._stand_in = torch.compile(self._stand_in) if gates.is_cuda else self._stand_in

    @override
    def _gates(self) -> Tracks:
        return self.race.mine

    @override
    def _guess(self, view: View) -> Found:
        (n, g), random, device = self.hard.shape, self.random, self.hard.device
        chance = torch.rand(n, g + 3, 8, generator=random, device=device)
        normal = torch.randn(n, g + 1, 4, 4, generator=random, device=device)
        mine = self.race.mine
        return self._stand_in(view, mine.middles, mine.headings, mine.count, chance, normal)

    def _stand_in(
        self,
        view: View,
        middles: Tensor,
        headings: Tensor,
        count: Tensor,
        chance: Tensor,
        normal: Tensor,
    ) -> Found:
        g = headings.shape[1]
        tracks = Tracks(self.race.room, middles, headings, count)
        c = find_corners(self.scene, tracks, view, self.lens)
        size = c.size.clamp(0, 400)[..., None].expand(-1, -1, 4)
        share = between(size, SIZES, FOUND) / (1 - UNSEEABLE)
        share = torch.where(self.hard[..., None] < UNSEEABLE, 0.05, share)
        found = c.seen & (chance[:, :g, :4] < share)
        wild = 1 + 4 * (chance[:, :g, 4:, None] < WILD)
        spot = c.spot + between(size, SIZES, OFF)[..., None] * wild * normal[:, :g, :, :2]
        near = between(size, SIZES, OFF_MIDDLE)[..., None] * normal[:, :g, :, 2:]
        made_up = chance[:, g : g + 2, :2] * self.edges
        return Found(
            torch.cat((spot.flatten(1, 2), made_up), 1),
            torch.cat(
                ((c.middle[:, :, None] + near).flatten(1, 2), made_up + 20 * normal[:, g, :2, :2]),
                1,
            ),
            torch.cat((found.flatten(1).float(), (chance[:, g + 2, :2] < INVENTED / 2).float()), 1),
        )
