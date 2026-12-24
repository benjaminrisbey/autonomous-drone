"""What the drone's camera would have got in another room, drawn again by the simulator, and what
the real detector finds in it. The flight itself stays as it was. No window is needed here."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from typing import Protocol

import numpy as np
import torch
from torch import Tensor

from air65.navigation.eyes import DRAWN_BADNESS, READOUT_S
from air65.navigation.joint_sight import DETECTOR
from air65.trials.best_run import matched
from air65.vision.camera import Lens, View
from air65.vision.detector import SURE, Detector, corners_in
from air65.vision.pipework import MAGENTA, Pipework, find_joints
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.render import Renderer
from air65.vision.video import Settings, analog

from .take import Picture, Take

AT_ONCE = 8  # pictures, on the graphics card
MOST = 32  # answers of the detector in a picture
EXPOSURE_S = 0.004
WHITE, SLEEVE_M = 0.8, 0.03  # of the pipes, and how far a joint reaches along them
STALE = 45  # pictures: an older one isn't shown while the right one is being drawn
SPARE_BYTES = 4 * 2**30  # that must be free on the graphics card, or a training may need them


@dataclass(frozen=True)
class Shot:
    """One picture, and what was found in it."""

    pixels: np.ndarray  # (HEIGHT, WIDTH, 3), bytes
    marks: list[list[float]]  # as best_run.matched() has them


def best_device() -> str:
    """The graphics card, if there is one that nothing else fills."""
    free = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > SPARE_BYTES
    return "cuda" if free else "cpu"


@lru_cache(maxsize=2)
def _tools(device: str) -> tuple[Renderer, Detector]:
    return Renderer(compiled=device == "cuda"), Detector.load(DETECTOR).to(device).eval()


def turning(attitude: np.ndarray, dt: float) -> np.ndarray:
    """How fast a drone turns, (k, 3) in its own axes in rad/s, from its attitudes (k, 4)."""
    change = np.gradient(attitude, dt, axis=0)
    w, v = attitude[:, :1], attitude[:, 1:]
    return 2 * (w * change[:, 1:] - change[:, :1] * v - np.cross(v, change[:, 1:]))


class Drawing(Protocol):
    """What draws pictures of a flight by their numbers, `at_once` or fewer."""

    at_once: int

    def shots(self, which: list[int]) -> list[Shot]: ...


class Camera:
    """The drone's camera on one flight, in a room that stands round it."""

    def __init__(
        self, take: Take, rooms: RealRooms, spot: np.ndarray, size: float, device: str
    ) -> None:
        if not take.track:
            raise ValueError("a flight without a track has no joints to find")

        def numbers(values: object) -> Tensor:
            return torch.tensor(np.array(values), dtype=torch.float32, device=device)

        self.device, self.tools = device, _tools(device)
        flyer, pictures = take.flyers[0], take.more["pictures"]
        rows = np.clip([p["at"] for p in pictures], 0, len(flyer.place) - 1).astype(int)
        rate = take.rows["rate"] if "rate" in take.rows else turning(flyer.attitude, take.dt)
        speed = np.gradient(flyer.place, take.dt, axis=0)
        self.states = [numbers(x[rows]) for x in (flyer.place, flyer.attitude, speed, rate)]
        self.lens = Lens(**take.more["lens"])
        self.work = Pipework(
            numbers(take.track["pipes"])[None],
            numbers(take.track["joints"])[None],
            torch.full((1, 3), WHITE, device=device),
            numbers(MAGENTA)[None],
            torch.full((1,), SLEEVE_M, device=device),
        )
        parts = {name: part for name, part in vars(rooms).items() if name != "names"}
        self.scene = RealScene(
            RealRooms(rooms.names, **{name: part.to(device) for name, part in parts.items()}),
            torch.zeros(1, dtype=torch.long, device=device),
            numbers(spot)[None],
            torch.zeros(1, device=device),
            torch.full((1,), size, device=device),
        )
        self.random = torch.Generator(device=device).manual_seed(0)
        self.settings = Settings.random(1, self.random)
        self.settings.text[:] = self.settings.edge[:] = False
        self.at_once = AT_ONCE if device == "cuda" else 1

    @torch.no_grad()
    def shots(self, which: list[int]) -> list[Shot]:
        """These pictures of the flight, `at_once` or fewer."""
        wanted, k = len(which), self.at_once  # always as many: it is compiled
        which = which + which[:1] * (k - wanted)
        same = torch.zeros(k, dtype=torch.long, device=self.device)
        scene, work = self.scene.pick(same), self.work.pick(same)
        settings = self.settings.pick(same)
        view = View(
            *(x[which] for x in self.states), torch.full((k,), READOUT_S, device=self.device)
        )
        renderer, detector = self.tools
        exposure = torch.full((k,), EXPOSURE_S, device=self.device)
        light = renderer.draw(scene, work, view, self.lens, exposure, self.random)
        video = analog(light, self.random, DRAWN_BADNESS, settings)
        found = corners_in(detector(video), MOST)
        c = find_joints(scene, work, view, self.lens)
        ought = (c.seen[..., 0] & c.fair).cpu()
        spots, sizes = c.spot[:, :, 0].cpu(), c.size.cpu()
        answers, sure = found.spot.cpu(), found.sure.cpu()
        pixels = (video * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return [
            Shot(
                pixels[i].copy(),
                matched(answers[i][sure[i] > SURE], spots[i][ought[i]], sizes[i][ought[i]]),
            )
            for i in range(wanted)
        ]


class Again:
    """Draws the pictures of a flight in the background, those that are needed next first."""

    def __init__(self, take: Take, camera: Callable[[], Drawing]) -> None:
        """`camera` makes the camera, which takes a while, so that is done in the background too."""
        self.take, self.many = take, len(take.more["pictures"])
        self.done: dict[int, Shot] = {}
        self.failed: str | None = None
        self._next, self._closed = 0, False
        self.worker = threading.Thread(target=self._work, args=(camera,), daemon=True)
        self.worker.start()

    def close(self) -> None:
        self._closed = True

    def wanted(self, most: int) -> list[int]:
        """The next to draw, from what is shown now to the end, and then those before."""
        begin = self._next
        order = (*range(begin, self.many), *range(begin))
        return list(islice((number for number in order if number not in self.done), most))

    def _work(self, make: Callable[[], Drawing]) -> None:
        try:
            camera = make()
            while not self._closed and (which := self.wanted(camera.at_once)):
                self.done.update(zip(which, camera.shots(which), strict=True))
        except (OSError, RuntimeError) as error:  # the graphics card is full, most likely
            self.failed = str(error).split("\n", maxsplit=1)[0]

    def at(self, t: float) -> tuple[Picture, np.ndarray] | None:
        """The picture that the network would have had then, or the last one that is drawn."""
        take, row = self.take, self.take.row(t)
        number = int(take.rows["picture"][row])
        self._next = max(number, 0)
        for older in range(number, max(number - STALE, -1), -1):
            if shot := self.done.get(older):
                marks = np.array(shot.marks, dtype=float).reshape(-1, 3)
                age = (row - take.more["pictures"][older]["at"]) * take.dt
                return Picture(older, marks, age, None), shot.pixels
        return None
