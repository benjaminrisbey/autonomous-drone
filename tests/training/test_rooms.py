"""Fetching real rooms and getting them ready. Nothing here asks the network."""

import hashlib
import json

import numpy as np
import pytest
import torch

from air65.training import rooms
from air65.vision.real_rooms import directions


def packed(raw: np.ndarray) -> bytes:
    """A Radiance picture (h, w, 4) in bytes: runs where a value comes again, and the rest as is."""
    high, wide, _ = raw.shape
    out = bytearray(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (high, wide))
    for line in raw:
        out += bytes((2, 2, wide >> 8, wide & 255))
        for colour in line.T:
            x = 0
            while x < wide:
                run = 1
                while x + run < wide and run < 127 and colour[x + run] == colour[x]:
                    run += 1
                if run > 2:
                    out += bytes((128 + run, colour[x]))
                else:
                    run = min(5, wide - x)
                    out += bytes((run, *colour[x : x + run]))
                x += run
    return bytes(out)


@pytest.fixture
def photo(tmp_path):
    raw = np.random.default_rng(0).integers(0, 4, (16, 300, 4), np.uint8) // 3 * 60 + 100
    path = tmp_path / "hall.hdr"
    path.write_bytes(packed(raw.astype(np.uint8)))
    return path, raw.astype(np.float32)


def test_every_room_is_there_once_and_most_are_to_learn_from():
    learned, tested = (rooms.listed(part) for part in rooms.PARTS)
    assert len(set(learned + tested)) == len(learned) + len(tested)
    assert len(learned) == 4 * len(tested) == 112


def test_a_photo_is_read_as_it_was_written(photo):
    path, raw = photo
    light = rooms.read_hdr(path)
    truth = raw[..., :3] / 256 * 2.0 ** (raw[..., 3:] - 128)
    torch.testing.assert_close(light, torch.from_numpy(truth))
    path.write_bytes(path.read_bytes().replace(b"-Y", b"+Y"))
    with pytest.raises(ValueError, match="can read"):
        rooms.read_hdr(path)


def test_a_photo_becomes_a_room(photo):
    ready = rooms.room(photo[0])
    assert ready.names == ("hall",)
    assert ready.light.float().mean().item() == pytest.approx(0.4, rel=0.05)
    down = directions()[..., 2]
    floor = down > 0.5  # nothing but floor is that far down
    torch.testing.assert_close(
        down[floor] / ready.near[0][floor].float(),
        torch.full((int(floor.sum()),), 1.5),
        rtol=1e-3,
        atol=0,
    )
    assert ready.free_m.item() == pytest.approx(0.95 * 1.5, rel=1e-3)


def test_a_photo_is_fetched_once_and_checked(tmp_path):
    asked = []

    def get(address: str, sent: bytes = b"a photo") -> bytes:
        asked.append(address)
        if address == "there/hall.hdr":
            return sent
        md5 = hashlib.md5(b"a photo", usedforsecurity=False).hexdigest()
        told = {"url": "https://there/hall.hdr", "md5": md5}
        return json.dumps({"hdri": {"2k": {"hdr": told}}}).encode()

    with pytest.raises(ValueError, match="hall"):
        rooms.fetch("hall", tmp_path, lambda address: get(address, b"half a ph"))
    assert not list(tmp_path.iterdir())
    for _ in range(2):
        assert rooms.fetch("hall", tmp_path, get).read_bytes() == b"a photo"
    assert asked == ["api.polyhaven.com/files/hall", "there/hall.hdr"] * 2
