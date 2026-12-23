"""The first drone's video as the computer would get it, and what the detector finds in it, for the
viewer. Needs an NVIDIA GPU."""

import json
import threading
from dataclasses import replace
from pathlib import Path

import torch

from .camera import HEIGHT, WIDTH, Lens, View
from .course import Tracks
from .detector import Detector, Found, corners_in
from .race import Race
from .render import Renderer, random_scenes
from .train_detector import SURE
from .video import analog

ORANGE = (1.0, 0.18, 0.02)


class Feed:
    def __init__(self, detector: Path):
        self.detector = Detector.load(detector).cuda()
        self.renderer = Renderer(compile=False)  # quick enough for one picture at a time
        self.random = torch.Generator(device="cuda")
        self.lock = threading.Lock()  # pages may ask at the same time
        self.track, self.scene = None, None

    @torch.no_grad()
    def picture(self, race: Race, track: int) -> tuple[bytes, str]:
        """The picture now, as RGBA bytes, and JSON for the corners found in it: x, y, and the x
        and y of the middle of its gate."""
        with self.lock:
            sim, mine = race.sim, race.mine
            if track != self.track:  # another track, another made-up room
                self.random.manual_seed(track + 100)
                scene = random_scenes(1, race.room, self.random, testing=True)
                paint = scene.gate_colours.clone()
                paint[:, 0] = torch.tensor(ORANGE)
                self.scene = replace(scene, gate_colours=paint, gate_stripe=0 * scene.gate_stripe)
                self.track = track

            def first(x: torch.Tensor) -> torch.Tensor:
                x = x[:1].cuda()
                return x.float() if x.is_floating_point() else x

            tracks = Tracks(race.room, first(mine.middles), first(mine.headings), first(mine.count))
            some = torch.full((1,), 0.008, device="cuda")
            view = View(
                *(first(x) for x in (sim.position, sim.attitude, sim.velocity, sim.rate)), some
            )
            light = self.renderer.draw(self.scene, tracks, view, Lens(), some / 2, self.random)
            # The same camera settings every time, or the picture would flicker.
            self.random.manual_seed(int(race.time[0].item() * 100) % 4 + 1)
            video = analog(light, self.random, badness=0.1)
            found = corners_in(self.detector(video))
            return packed(video[0], Found(found.spot[0], found.middle[0], found.sure[0]))


@torch.no_grad()
def packed(video: torch.Tensor, found: Found) -> tuple[bytes, str]:
    """One picture (3, HEIGHT, WIDTH) and what was found in it, as the page wants them."""
    good = found.sure > SURE
    corners = torch.cat((found.spot[good], found.middle[good]), -1)
    rgba = torch.ones(HEIGHT, WIDTH, 4, device="cuda")
    rgba[..., :3] = video.permute(1, 2, 0)
    data = (rgba * 255).round().byte().cpu().numpy().tobytes()
    return data, json.dumps([[round(v, 1) for v in row] for row in corners.tolist()])
