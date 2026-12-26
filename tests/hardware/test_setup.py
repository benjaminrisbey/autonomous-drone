"""That a setup file is understood as it is meant, or refused."""

import pytest

from air65.hardware.setup import Setup
from shared import EXAMPLE_SETUP

NEEDED = """
[video]
input = "/dev/video0"

[radio]
port = "/dev/ttyUSB0"
baud = 420000
"""


def read(folder, text: str) -> Setup:
    path = folder / "my-drone.toml"
    path.write_text(text, encoding="utf-8")
    return Setup.read(path)


def test_what_is_left_out_is_as_usual(tmp_path):
    setup = read(tmp_path, NEEDED)
    assert setup.place is None
    assert setup.settings is None
    assert setup.sticks_late_s == 0.015


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (NEEDED + "\n[lense]\ntilt_deg = 35.0\n", r"says \[lense\], which means nothing"),
        (NEEDED + "\n[lens]\ntilt = 35.0\n", r"says tilt in \[lens\]"),
        (NEEDED.replace("baud", "bauds"), r"says bauds in \[radio\]"),
        ("setings = 'a.txt'\n" + NEEDED, "says setings, which means nothing"),
        ("lens = 160\n" + NEEDED, "has lens as a value"),
        ("[radio]\nport = 'a'\nbaud = 1\n", r"doesn't say input in \[video\]"),
        (NEEDED + "\n[start]\nnorth_m = 0.0\neast_m = 1.0\n", r"doesn't say heading_deg in \[st"),
        (NEEDED + "\n[[gates]]\nnorth_m = 0.0\n", "says gates"),
    ],
)
def test_a_word_that_nothing_reads_is_refused(tmp_path, text, why):
    """It is most likely misspelt, and the flight would go by the usual number instead."""
    with pytest.raises(ValueError, match=why):
        read(tmp_path, text)


def test_everything_the_example_offers_is_understood(tmp_path):
    """Also what is switched off there with a # in front."""
    text = EXAMPLE_SETUP.read_text(encoding="utf-8")
    for offered in ("loop_s = 0.045", "[drone]", "max_thrust_n = 0.17"):
        assert f"\n# {offered}\n" in text
        text = text.replace(f"\n# {offered}\n", f"\n{offered}\n")
    setup = read(tmp_path, text)
    assert setup.loop_s == 0.045
    assert setup.numbers == {"max_thrust_n": 0.17}
