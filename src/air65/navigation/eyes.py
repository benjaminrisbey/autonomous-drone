"""The camera of each drone, and what the detector finds in its pictures.

Drawing all the pictures for 1,000 drones would take over an hour. So there is also a stand-in for
the detector: it works out where the joints are, and then misses, shifts and invents as many as the
real one was measured to.
"""

from enum import Enum
from fractions import Fraction
from typing import overload

import torch
from torch import Tensor

from air65.paths import DETECTOR
from air65.physics.sim import STICK_HZ
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit_race import CircuitRace
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import Detector, Found, corners_in
from air65.vision.pipework import find_joints, of_circuits
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.render import Renderer, Scene, random_scenes
from air65.vision.video import Settings, analog

PICTURES_HZ = 60  # that the camera takes
_OF_FRAMES = Fraction(PICTURES_HZ, round(STICK_HZ))  # the radio's, of which it has fewer: 3 for 5
READOUT_S = 0.009

# The detector that was trained in real rooms too, by how large a joint looks in pixels: the share
# found and the typical error in pixels. detector_figures.py measured them on 1,920 pictures from
# racing drones with a fairly good link, with pipes drawn into photos of 28 real rooms that it had
# never seen. In made-up rooms it finds 1 to 4 in 100 more, errs a little less, and invents 0.44.
SIZES = (2.8, 3.6, 5.4, 9.6, 16.5)
FOUND = (0.69, 0.79, 0.86, 0.89, 0.82)
OFF = (0.45, 0.47, 0.57, 0.76, 1.10)
WILD = 0.07  # share of errors that are five times as large
INVENTED = 0.47  # answers in each picture that belong to nothing
DRAWN_BADNESS = 0.15  # of the radio link, in pictures that are drawn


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


def taken_before(frame: int) -> float:
    """And how many of the radio's frames before this one, which is filmed(), it really does so:
    less than one, as its pictures come evenly."""
    pictures, frames = _OF_FRAMES.as_integer_ratio()
    return pictures * frame % frames / pictures


def between(x: Tensor, xs: tuple[float, ...], ys: tuple[float, ...]) -> Tensor:
    """Straight lines between the points of a table."""
    a, b = (torch.tensor(v, device=x.device, dtype=x.dtype) for v in (xs, ys))
    i = torch.searchsorted(a, x.contiguous()).clamp(1, len(a) - 1)
    share = ((x - a[i - 1]) / (a[i] - a[i - 1])).clamp(0, 1)
    return b[i - 1] + (b[i] - b[i - 1]) * share


class JointEyes:
    """Takes 60 pictures a second from each drone and says which joints were found in them, late."""

    def __init__(
        self, race: CircuitRace, seed: int, draw: Draw = Draw.NONE, conditions: Conditions = REAL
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
        self.scene: Scene | RealScene = random_scenes(n, race.room, self.random, testing=True)
        self.edges = torch.tensor([float(WIDTH), float(HEIGHT)], device=device)
        self.work = of_circuits(race.mine, self.random)
        self._stand_in = torch.compile(self._stand_in)
        self.draw = Draw(draw)
        # The first drone's last drawn picture and what was found in it.
        self.latest: tuple[Tensor, Found] | None = None
        if self.draw is not Draw.NONE:
            alone = n == 1 or self.draw is Draw.FIRST
            self.settings = Settings.random(n, self.random)
            self.detector = Detector.load(DETECTOR).to(device)
            if alone:
                self.detector = torch.compile(self.detector)
            self.renderer = Renderer()
            self.at_once = 1 if alone else 16  # always as many: it is compiled

    def move_to(self, rooms: RealRooms) -> None:
        """Puts what they fly round in real rooms, in the middle of where the photo was taken."""
        self.scene = rooms.around(torch.zeros_like(self.race.sim.position), self.random)

    def _guess(self, view: View) -> Found:
        """What the detector might find in these pictures, without drawing them."""
        (n, j), random = self.work.joints.shape[:2], self.random
        chance = torch.rand(n, j + 3, 2, generator=random, device=random.device)
        normal = torch.randn(n, j, 2, generator=random, device=random.device)
        return self._stand_in(view, chance, normal)

    def _stand_in(self, view: View, chance: Tensor, normal: Tensor) -> Found:
        j = self.work.joints.shape[1]
        c = find_joints(self.scene, self.work, view, self.lens)
        found = c.seen[..., 0] & (chance[:, :j, 0] < between(c.size, SIZES, FOUND))
        wild = 1 + 4 * (chance[:, :j, 1:] < WILD)
        spot = c.spot[:, :, 0] + between(c.size, SIZES, OFF)[..., None] * wild * normal
        spot = torch.cat((spot, chance[:, j : j + 2] * self.edges), 1)
        made_up = chance[:, j + 2] < INVENTED / 2
        return Found(spot, spot, torch.cat((found, made_up), 1).float())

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
        # Of many, those on the floor need none. One alone may be the stand-in, which films on.
        down = self.race.sim.crashed & (n > 1)
        wanted = (mask & ~down).nonzero()[:, 0]
        if not len(wanted):
            return Found(spot, middle, sure)
        spare = -len(wanted) % self.at_once
        for some in torch.cat((wanted, wanted[:1].expand(spare))).split(self.at_once):
            light = self.renderer.draw(
                self.scene.pick(some),
                self.work.pick(some),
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
