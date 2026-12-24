"""Draws the film of a kept run: what a sharp camera in the drone's place would see, and under it
the picture that its detector was given at that moment. Both are in one film, so that they can't
drift apart when it is played.
"""

import argparse
import subprocess
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from air65.hardware.receiver import piped
from air65.records.footage import RAW, ffmpeg_with
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.pipework import Pipework
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.render import Renderer, Scene

FILM = "run.mp4"
LINES = 180  # of the camera's own HEIGHT that the sharp picture shows, the middle ones
EXPOSURE_S = 0.0012
GOLDEN = 0.618034  # its multiples spread evenly, whatever their number
GAIN = 0.8  # of the light, before it is developed


@dataclass(frozen=True)
class Look:
    """How the film is drawn."""

    hz: int = 60
    wide: int = 1536
    high: int = 768
    samples: int = 4  # rays for each pixel
    crf: int = 19  # how much the encoder leaves out, less for a lower number

    @property
    def step(self) -> float:
        """The size of a pixel, in the camera's own."""
        return LINES / self.high


def add_options(parser: argparse.ArgumentParser) -> None:
    usual = Look()
    parser.add_argument("--hz", type=int, default=usual.hz, help="pictures a second of the film")
    parser.add_argument("--wide", type=int, default=usual.wide, help="of the film, pixels")
    parser.add_argument("--samples", type=int, default=usual.samples, help="rays for each pixel")


def look_from(args: argparse.Namespace) -> Look:
    wide = args.wide // 4 * 4
    return Look(args.hz, wide, wide // 2, args.samples)


def keep(folder: Path, scene: Scene | RealScene, work: Pipework, lens: Lens) -> None:
    """Saves what drawing the run again needs besides the run itself."""
    parts: dict[str, Any] = {"work": vars(work), "lens": vars(lens)}
    if isinstance(scene, RealScene):
        parts["rooms"] = vars(scene.rooms)
        parts["scene"] = {
            f.name: getattr(scene, f.name) for f in fields(scene) if f.name != "rooms"
        }
    else:
        parts["scene"] = vars(scene)
    torch.save(_on(parts, "cpu"), folder / "place.pt")


def _on(parts: Any, device: str) -> Any:
    if isinstance(parts, dict):
        return {name: _on(part, device) for name, part in parts.items()}
    return parts.to(device).clone() if isinstance(parts, Tensor) else parts


def kept(folder: Path, device: str) -> tuple[Scene | RealScene, Pipework, Lens]:
    parts = _on(torch.load(folder / "place.pt", map_location="cpu", weights_only=True), device)
    rooms = parts.get("rooms")
    scene = RealScene(RealRooms(**rooms), **parts["scene"]) if rooms else Scene(**parts["scene"])
    return scene, Pipework(**parts["work"]), Lens(**parts["lens"])


class Sharp:
    """A camera without faults, in the drone's place and with its lens."""

    def __init__(self, folder: Path, look: Look, device: str) -> None:
        self.scene, self.work, self.lens = kept(folder, device)
        self.look, self.device = look, device
        self.renderer = Renderer(compiled=device != "cpu")
        y, x = torch.meshgrid(
            torch.arange(look.high, device=device),
            torch.arange(look.wide, device=device),
            indexing="ij",
        )
        self.corner = torch.stack((x, y), -1).view(1, -1, 2).float()
        across, down = look.wide * look.step, look.high * look.step
        self.off = torch.tensor([(WIDTH - across) / 2, (HEIGHT - down) / 2], device=device)

    @torch.no_grad()
    def light(self, state: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
        """One picture (high, wide, 3) of light, from a state of the drone."""
        k, samples = self.corner.shape[1], self.look.samples
        view = View(*state, torch.zeros(1, device=self.device))
        total = torch.zeros(1, k, 3, device=self.device)
        for i in range(samples):
            # Every pixel is looked through at the same places and moments: chance would leave
            # grain in the picture, which a film has to spend most of its bytes on.
            within = torch.tensor([(i + 0.5) / samples, (i * GOLDEN + 0.5) % 1], device=self.device)
            pixels = (self.corner + within) * self.look.step + self.off
            moment = torch.full(
                (1, k), ((i + 0.5) / samples - 0.5) * EXPOSURE_S, device=self.device
            )
            start, way = view.looking(self.lens.rays(pixels), moment)
            total += self.renderer.light(self.scene, self.work, start, way)
        return (total / samples).view(self.look.high, self.look.wide, 3)


def developed(light: Tensor, gain: float) -> Tensor:
    """Light as whole numbers for a screen, by a curve like a film's: lamps don't burn out."""
    x = light * gain
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)
    return (x.clamp(0, 1) ** (1 / 2.2) * 255).round().byte()


def encoder(path: Path, wide: int, high: int, hz: int, crf: int) -> subprocess.Popen[bytes]:
    """An ffmpeg that makes a film for browsers of the raw pictures it is given."""
    return subprocess.Popen(
        ffmpeg_with(
            *("-y", *RAW, "-video_size", f"{wide}x{high}", "-framerate", str(hz), "-i", "pipe:0"),
            *("-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709"),
            *("-color_primaries", "bt709", "-color_trc", "bt709"),
            *("-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"),
            # Any place in it is soon found: every quarter of a second can be begun from.
            *("-g", str(hz // 4), "-bf", "0", "-threads", "4", "-movflags", "+faststart"),
            str(path),
        ),
        stdin=subprocess.PIPE,
    )


def draw(
    folder: Path,
    poses: tuple[Tensor, Tensor, Tensor, Tensor],
    told: dict[str, Any],
    look: Look,
    device: str,
) -> dict[str, Any]:
    """Draws the film of a kept run, a picture for each of these poses. Returns how it is laid
    out, for the page."""
    sharp, seen = Sharp(folder, look, device), np.load(folder / "seen.npy", mmap_mode="r")
    came, dt = told["rows"]["picture"], told["dt"]
    k, started = len(poses[0]), time.monotonic()
    unfinished = folder / f"unfinished-{FILM}"
    writer = encoder(unfinished, look.wide, look.high + HEIGHT, look.hz, look.crf)
    sink = piped(writer.stdin)
    for i in range(k):
        state = tuple(x[i : i + 1].to(device) for x in poses)
        sheet = np.zeros((look.high + HEIGHT, look.wide, 3), np.uint8)
        sheet[: look.high] = developed(sharp.light(state), GAIN).cpu().numpy()  # ty: ignore[invalid-argument-type]
        number = int(came[min(int(i / look.hz / dt), len(came) - 1)])
        if number >= 0:
            sheet[look.high :, :WIDTH] = seen[number]
        sink.write(sheet.tobytes())
        if i % (5 * look.hz) == 0:
            print(f"  {i} of {k} pictures, after {time.monotonic() - started:.0f} s", flush=True)
    sink.close()
    if writer.wait():
        raise OSError("ffmpeg could not make the film")
    unfinished.replace(folder / FILM)
    return {"hz": look.hz, "wide": look.wide, "high": look.high, "lines": LINES, "pictures": k}
