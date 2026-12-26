"""What is installed on a cluster, with a stand-in for uv."""

import shutil
import subprocess

from air65.clusters.send import UV, Code
from air65.clusters.site import Site

# As the real one does, it takes a package for installed once the list of its files is there.
STAND_IN = """#!/bin/bash
[ $1 = --version ] && { echo "uv VERSION (a stand-in)"; exit; }
[ $1 = venv ] && { rm -rf ${@: -1}; mkdir -p ${@: -1}; exit; }
at="$UV_PROJECT_ENVIRONMENT/lib"
[ -e "$at/tiny.dist-info" ] && exit
mkdir -p "$at"
echo > "$at/tiny.dist-info"
[ -e broken-off ] && exit 1
echo "part = 1" > "$at/tiny.py"
""".replace("VERSION", UV)


def test_packages_are_installed_whole_and_missed_when_they_go(tmp_path):
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(STAND_IN)
    uv.chmod(0o755)
    site = Site("N", "n", "/x", {"time": "04:00:00"})
    code = Code("c0de", b"3.12", b"packages")
    lines = f"set -eu -o pipefail\n{code.installing(site)}"
    env = tmp_path / "envs" / code.environment(site.torch)
    package = env / "lib" / "tiny.py"
    (tmp_path / "versions" / "c0de").mkdir(parents=True)
    (tmp_path / "versions" / "c0de" / ".python-version").write_text("3.12")

    def install() -> tuple[int, str]:
        asked = ["bash", "-c", lines]
        done = subprocess.run(asked, cwd=tmp_path, capture_output=True, text=True, check=False)
        return done.returncode, done.stderr

    (tmp_path / "broken-off").touch()
    assert install() == (1, "")
    (tmp_path / "broken-off").unlink()
    assert install() == (0, "")
    assert package.exists()
    (package.parent / "tiny.pyc").write_text("as Python leaves them")
    assert install() == (0, "")
    package.unlink()
    code_there, said = install()
    assert code_there == 1
    assert f"delete envs/{env.name} and cache/uv in {tmp_path}" in said
    shutil.rmtree(env)
    assert install() == (0, "")
    assert package.exists()
