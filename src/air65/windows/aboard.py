"""What one drone's camera sees: its picture as the computer on the ground gets it, and which joints
were recognised in it."""

import math
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

from air65.navigation.eyes import READOUT_S, with_orange_gates
from air65.navigation.joint_sight import JointSight
from air65.tracks.course import Tracks
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.pipework import Pipework, find_joints, of_circuits
from air65.vision.render import Renderer, Scene, random_scenes
from air65.vision.video import Settings, analog

from .crowd import AGE, Crowd, PipeCrowd, RaceMoment
from .film import Film

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

BADNESS = 0.06  # of the radio link: a good one, or a small picture would show little
EXPOSURE_S = 0.004
SHARE = 0.15  # of the time that the pictures may take, because the drones wait for them
SHORTEST_S = 0.03  # from one picture to the next
FULL_S = 5.0  # until another try, when the graphics card has no room for one


def _one[T: DataclassInstance](things: T, which: Tensor) -> T:
    """Only one of many, where every field has a row for each."""
    return type(things)(*(getattr(things, f.name)[which] for f in fields(things)))


@dataclass(frozen=True)
class Camera:
    """One drone's camera, and what stands round it. Every tensor is for one picture."""

    room: Scene  # which is made up
    stands: Pipework | Tracks
    lens: Lens
    readout_s: Tensor
    settings: Settings
    random: torch.Generator

    @classmethod
    @torch.no_grad()
    def of(cls, flock: Crowd | PipeCrowd, drone: int) -> "Camera":
        """The very camera and room that this drone flies by. One that is told its place has none,
        and gets such as it could have."""
        link, sim = flock.pilot.link, flock.race.sim
        one = torch.tensor([drone], device=sim.device)
        random = torch.Generator(device=sim.device).manual_seed(drone)
        settings = Settings.random(1, random)
        # Text on the picture would hide what little there is to see.
        settings.text[:] = settings.edge[:] = False
        if isinstance(link, JointSight):
            eyes = link.eyes
            room, stands, lens = _one(eyes.scene, one), eyes.work.pick(one), _one(eyes.lens, one)
            return cls(room, stands, lens, eyes.readout[one], settings, random)
        room = random_scenes(1, flock.room, random, testing=True)
        readout = torch.full((1,), READOUT_S).to(sim.position)
        if isinstance(flock, PipeCrowd):
            stands = of_circuits(flock.race.mine.pick(one), random)
        else:
            room, stands = with_orange_gates(room), flock.race.mine.pick(one)
        return cls(room, stands, Lens(), readout, settings, random)

    @torch.no_grad()
    def take(self, renderer: Renderer, flying: np.ndarray) -> "Picture":
        """A picture from where a drone flies like this, as in Film.flying()."""
        state = torch.from_numpy(flying).to(self.readout_s)[None]
        view = View(state[:, :3], state[:, 3:7], state[:, 7:10], state[:, 10:], self.readout_s)
        exposure = torch.full_like(self.readout_s, EXPOSURE_S)
        light = renderer.draw(self.room, self.stands, view, self.lens, exposure, self.random)
        video = analog(light, self.random, BADNESS, self.settings)[0]
        rgba = torch.ones(HEIGHT, WIDTH, 4, device=video.device)
        rgba[..., :3] = video.permute(1, 2, 0)
        pixels = (rgba * 255).round().byte().cpu().numpy()
        if isinstance(self.stands, Tracks):
            return Picture(pixels, np.zeros((0, 2)), np.zeros(0, dtype=bool))
        joints = find_joints(self.room, self.stands, view, self.lens)
        spots, seen = joints.spot[0, :, 0], joints.seen[0, :, 0]
        return Picture(pixels, spots.cpu().numpy(), seen.cpu().numpy())


@dataclass(frozen=True)
class Picture:
    """What a camera saw, and where in it the joints are."""

    pixels: np.ndarray  # (HEIGHT, WIDTH, 4), RGBA
    spots: np.ndarray  # (joints, 2), in pixels
    in_view: np.ndarray  # (joints,), those that nothing hides


class Painter:
    """Draws such pictures of the drones that fly in this very program."""

    def __init__(self) -> None:
        self.renderer = Renderer(compiled=False)  # quick enough for one picture at a time
        self.camera: tuple[Crowd | PipeCrowd, int, int, Camera] | None = None

    def draw(self, flock: Crowd | PipeCrowd, drone: int, flying: np.ndarray) -> Picture:
        if not self.camera or self.camera[:3] != (flock, flock.track, drone):
            self.camera = flock, flock.track, drone, Camera.of(flock, drone)
        return self.camera[3].take(self.renderer, flying)


@dataclass(frozen=True)
class Shot:
    """A picture, and what is known about it."""

    drone: int
    taken: float  # the moment
    picture: Picture
    recognised: np.ndarray | None  # numbers of joints, or None if it doesn't fly by camera


@dataclass(frozen=True)
class Asked:
    """A picture that is on its way: what it will be of, and since when."""

    drone: int
    taken: float
    recognised: np.ndarray | None
    began_s: float
    picture: Future[tuple[Picture, float]]  # and how long it took to draw, s


class Aboard:
    """Keeps the latest picture of the followed drone. `ask` has one drawn, and says when it is
    there. Nobody waits for it: those that are wanted in the meantime are left out."""

    def __init__(self, ask: Callable[[int, np.ndarray], Future[tuple[Picture, float]]]) -> None:
        self.ask = ask
        self.coming: Asked | None = None
        self.shot: Shot | None = None
        self.full = False  # whether the graphics card had no room for the last one
        self.wait_until_s = 0.0

    def forget(self) -> None:
        """Another track, so nothing that was drawn is of use any more."""
        self.coming = self.shot = None

    def look(self, film: Film[RaceMoment], drone: int, moment_s: float) -> Shot | None:
        """The latest picture there is of what this drone has seen at the moment that is shown. It
        asks for a newer one if there is one to be had."""
        self._collect()
        number = math.floor(film.at)
        age_s = film[number].state[drone, AGE]
        taken = max(number - (0.0 if math.isnan(age_s) else age_s / moment_s), film.first)
        while film[math.floor(taken)].flights[drone] != film[number].flights[drone]:
            taken = math.floor(taken) + 1  # what it saw on the flight before is no longer true
        old = self.shot is None or (self.shot.drone, self.shot.taken) != (drone, taken)
        now_s = time.perf_counter()
        if old and self.coming is None and now_s > self.wait_until_s:
            picture = self.ask(drone, film.flying(drone, taken, moment_s))
            self.coming = Asked(drone, taken, film[number].recognised(drone), now_s, picture)
        return self.shot if self.shot and self.shot.drone == drone else None

    def _collect(self) -> None:
        """Takes the picture that was asked for, if it is there."""
        asked = self.coming
        if not asked or not asked.picture.done():
            return
        self.coming = None
        try:
            picture, took_s = asked.picture.result()
        except torch.OutOfMemoryError:  # while something is being trained
            self.shot, self.full = None, True
            self.wait_until_s = time.perf_counter() + FULL_S
            return
        self.shot, self.full = Shot(asked.drone, asked.taken, picture, asked.recognised), False
        self.wait_until_s = asked.began_s + max(took_s / SHARE, SHORTEST_S)
