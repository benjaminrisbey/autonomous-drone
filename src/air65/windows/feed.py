"""The first drone's video as the computer would get it, and what the detector finds in it, for
solo.py. Needs an NVIDIA GPU."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from air65.navigation.eyes import with_orange_gates
from air65.tracks.course import Tracks
from air65.tracks.race import Race
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import SURE, Detector, Found, corners_in
from air65.vision.render import Renderer, Scene, random_scenes
from air65.vision.video import Settings, analog


@dataclass(frozen=True)
class Video:
    """One picture, and what was found in it."""

    pixels: bytes  # RGBA
    corners: list[list[float]]  # x, y, and the x and y of the middle of its gate, in pixels

    @classmethod
    @torch.no_grad()
    def of(cls, picture: Tensor, found: Found) -> "Video":
        """From a picture (3, HEIGHT, WIDTH) and what the detector says of it."""
        good = found.sure > SURE
        corners = torch.cat((found.spot[good], found.middle[good]), -1)
        rgba = torch.ones(HEIGHT, WIDTH, 4, device=picture.device)
        rgba[..., :3] = picture.permute(1, 2, 0)
        return cls((rgba * 255).round().byte().cpu().numpy().tobytes(), corners.tolist())


class Feed:
    def __init__(self, detector: Path) -> None:
        self.detector = Detector.load(detector).cuda()
        self.renderer = Renderer(compiled=False)  # quick enough for one picture at a time
        self.random = torch.Generator(device="cuda")
        # The track it last drew, with the room that was made up for it and the video link's faults.
        self.made_up: tuple[int, Scene, Settings] | None = None

    @torch.no_grad()
    def picture(self, race: Race, track: int) -> Video:
        """What the first drone sees now. Only one thread may ask at a time."""
        sim, mine = race.sim, race.mine
        if self.made_up is None or self.made_up[0] != track:  # another track, another room
            self.random.manual_seed(track + 100)
            scene = with_orange_gates(random_scenes(1, race.room, self.random, testing=True))
            self.made_up = track, scene, Settings.random(1, self.random)
        _, scene, settings = self.made_up

        def first(x: Tensor) -> Tensor:
            x = x[:1].cuda()
            return x.float() if x.is_floating_point() else x

        tracks = Tracks(race.room, first(mine.middles), first(mine.headings), first(mine.count))
        some = torch.full((1,), 0.008, device="cuda")
        view = View(*(first(x) for x in (sim.position, sim.attitude, sim.velocity, sim.rate)), some)
        light = self.renderer.draw(scene, tracks, view, Lens(), some / 2, self.random)
        video = analog(light, self.random, 0.1, settings)
        found = corners_in(self.detector(video))
        return Video.of(video[0], Found(found.spot[0], found.middle[0], found.sure[0]))
