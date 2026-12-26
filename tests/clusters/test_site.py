"""What a settings file for a cluster has to say, and what it can't."""

import pytest

from air65.clusters.site import RefusedError, Site
from shared import ROOT

LEAST = """
name = "Cluster"
ssh = "cluster"
folder = "$HOME/air65"
[job]
time = "04:00:00"
"""


@pytest.fixture
def read(tmp_path):
    def from_text(text: str) -> Site:
        path = tmp_path / "my-site.toml"
        path.write_text(text, encoding="utf-8")
        return Site.read(path)

    return from_text


def test_the_example_can_be_read():
    site = Site.read(ROOT / "cluster.example.toml")
    assert site.job["gres"] == "gpu:1"
    assert site.own_torch is None


def test_the_least_that_has_to_be_said(read):
    site = read(LEAST)
    assert (site.slug, site.before, site.at_once) == ("cluster", (), 4)
    assert read(LEAST.replace("Cluster", "My Lab 2")).slug == "my-lab-2"


def test_a_torch_of_its_own(read):
    assert read('torch = "2.14.1+cu126"' + LEAST).own_torch == ("2.14.1", "cu126")


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("", "does not say name, ssh, folder, job"),
        (LEAST.replace('time = "04:00:00"', ""), "how long a job may take"),
        (LEAST + "array = 3", "gives that one itself"),
        (LEAST + '"time x" = 3', "no option of sbatch"),
        (LEAST + "wait = true", "gives that one itself"),
        (LEAST.replace("04:00:00", "00:02:00"), "has to be 4 minutes or more"),
        (LEAST.replace("04:00:00", "3"), "has to be 4 minutes or more"),
        (LEAST + 'comment = """a\nb"""', "one line is needed"),
        (LEAST + 'exclude = ["a", "b"]', "no option of sbatch"),
        (LEAST.replace("$HOME", "~"), "instead of ~"),
        (LEAST.replace('"cluster"', '"-oProxyCommand=x"'), "one plain word"),
        (LEAST.replace("$HOME", "$(rm x)"), "one plain word"),
        (LEAST.replace("Cluster", "../x"), "only letters"),
        ('at_once = "4"' + LEAST, "should be a int"),
        ("at_once = 0" + LEAST, "1 or more"),
        ('torch = "2.14"' + LEAST, "something like"),
        ('user = "me"' + LEAST, "says user, which means nothing"),
        ("name =", "can't be read"),
    ],
)
def test_what_is_refused(read, text, why):
    with pytest.raises(RefusedError, match=why):
        read(text)
