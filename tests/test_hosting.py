"""The keys of the site on the internet: what each lets in there, and that it lets nothing out."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "hosting" / "key.sh"
HOME, OTHER, ANOTHER = (f"ssh-ed25519 AAAAC3{name}" for name in ("home", "other", "another"))
# Stands in for ssh and for the server's side of it: runs what the key's line says.
SSH = """#!/bin/bash
SSH_ORIGINAL_COMMAND="${*:2}" exec bash -c "$LETS"
"""

pytestmark = pytest.mark.skipif(not shutil.which("rrsync"), reason="rrsync isn't installed")


@pytest.fixture
def let(tmp_path):
    """Lets a key into a folder of the server, and says which keys are in now, by folder."""
    keys = tmp_path / "authorized_keys"
    for folder in ("runs/machines/modal", "runs/machines/other"):
        (tmp_path / "srv" / folder).mkdir(parents=True)
    there = os.environ | {"AIR65_FILES": str(tmp_path / "srv"), "AIR65_KEYS": str(keys)}

    def let_in(folder: str, key: str) -> dict[str, str]:
        subprocess.run([SCRIPT, folder, key], env=there, check=True, capture_output=True)
        lines = [line.split('"') for line in keys.read_text(encoding="utf-8").splitlines()]
        assert all(rest.startswith(",restrict ") for _, _, rest in lines)
        return {how: rest.removeprefix(",restrict ") for _, how, rest in lines}

    return let_in


def test_each_folder_has_one_key_and_the_others_stay(let):
    let("runs/machines/modal", OTHER)
    assert list(let(".", HOME).values()) == [OTHER, HOME]
    assert sorted(let("runs/machines/modal", ANOTHER).values()) == [ANOTHER, HOME]
    assert list(let("runs/machines/modal", "none").values()) == [HOME]
    for folder, key in ((".", "ssh-rsa AAAA"), (".", f"{HOME}\n{OTHER}"), ("../etc", HOME)):
        with pytest.raises(subprocess.CalledProcessError):
            let(folder, key)


def test_the_key_of_another_computer_only_lets_files_into_its_folder(let, tmp_path):
    (how,) = let("runs/machines/modal", OTHER)
    ssh, here, server = tmp_path / "ssh", tmp_path / "here", tmp_path / "srv"
    ssh.write_text(SSH, encoding="utf-8")
    ssh.chmod(0o755)
    here.mkdir()
    (here / "a.log").write_text("a", encoding="utf-8")
    mine, secret = server / "runs/machines/modal", server / "runs/secret"
    secret.write_text("s", encoding="utf-8")
    (mine / "old").write_text("old", encoding="utf-8")

    def sync(*asked: str) -> bool:
        command = ["rsync", "-rlt", "-e", str(ssh), *asked]
        env = os.environ | {"LETS": how}
        return subprocess.run(command, env=env, capture_output=True, check=False).returncode == 0

    assert sync(f"{here}/", "x:")
    assert (mine / "a.log").read_text(encoding="utf-8") == "a"
    assert not sync("x:a.log", f"{tmp_path}/out")
    assert not sync("--delete", f"{here}/", "x:")
    assert (mine / "old").is_file()
    sync(f"{here}/a.log", "x:../../secret")
    sync(f"{here}/a.log", f"x:{secret}")
    # Nor over a link that it sends first.
    (here / "way").symlink_to(server / "runs")
    sync(f"{here}/", "x:")
    sync(f"{here}/a.log", "x:way/secret")
    assert secret.read_text(encoding="utf-8") == "s"
    assert sorted(path.name for path in (server / "runs").iterdir()) == ["machines", "secret"]
