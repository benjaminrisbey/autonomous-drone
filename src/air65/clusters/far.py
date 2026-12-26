"""Runs commands on a cluster and copies files to and from it, with the ssh and rsync of this
computer. How to log in is their business, and ~/.ssh/config's: nothing here knows a password, and
whatever they ask for, they ask the person at the keyboard.
"""

import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .site import RefusedError, Site

_BEGINS = "=== air65 begins ==="  # whatever a login prints before this is not an answer
_SSH = ("-T", "-o", "ConnectTimeout=30", "-o", "ServerAliveInterval=30")
_UNATTENDED = ("-o", "BatchMode=yes")  # fail rather than ask for a password
# Once nobody is there to notice that no answer comes: seconds for one, and for silence in a copy.
ANSWER_S, SILENT_S = 300, 120
_VANISHED = 24  # rsync's code when a file was gone by the time its turn came


class UnreachableError(RuntimeError):
    """The cluster could not be asked, or something failed there."""


def found(program: str) -> str:
    """Where this computer has that program."""
    place = shutil.which(program)
    if place is None:
        raise RefusedError(f"this needs {program}, which this computer doesn't have")
    return place


class Far:
    """A cluster that can be reached."""

    def __init__(self, site: Site) -> None:
        self.site = site
        self.unattended = False  # once nobody may be there to type a password

    @property
    def _ssh(self) -> tuple[str, ...]:
        return (found("ssh"), *_SSH, *(_UNATTENDED if self.unattended else ()))

    def run(self, lines: str, heard: bool = False) -> str:
        """Runs these lines of bash in the cluster's folder, as after a login, and returns what
        they print. They end at the first that fails. `heard` lets what they say on the side
        through to the terminal, for what takes long."""
        before = "\n".join(self.site.before)
        # In one piece, so that bash has read it all before a command there can read any of it. A
        # login shell that exits runs ~/.bash_logout, and Ubuntu's fails where there is no screen.
        # So the lines get a shell of their own, and this one becomes another program at the end.
        whole = f"""{{
{{
{before or ":"}
}} >&2
set -eu -o pipefail
mkdir -p "{self.site.folder}"
cd "{self.site.folder}"
echo "{_BEGINS}"
(
{lines}
)
exec true
}} < /dev/null
"""
        try:
            done = subprocess.run(
                [*self._ssh, self.site.ssh, "bash -l -s"],
                input=whole.encode(),
                stdout=subprocess.PIPE,
                stderr=None if heard else subprocess.PIPE,
                check=False,
                timeout=ANSWER_S if self.unattended else None,
            )
        except subprocess.TimeoutExpired as error:
            raise UnreachableError(f"{self.site.name}: no answer in {ANSWER_S} s") from error
        _, begun, answer = done.stdout.decode(errors="replace").partition(f"{_BEGINS}\n")
        if done.returncode:
            raise UnreachableError(f"{self.site.name}: {_last(done.stderr) or 'that failed there'}")
        if not begun:
            raise UnreachableError(
                f"{self.site.name}: a login file there, or a line of `before`, ended the shell or "
                "read what was meant for it"
            )
        return answer

    def folder(self) -> str:
        """The site's folder in full."""
        told = self.run("pwd -P").strip()
        if not re.fullmatch(r"/[\w./+@=-]+", told):
            raise UnreachableError(
                f"{self.site.name}: its folder {told!r} has characters in its name "
                "that would get in the way"
            )
        return told

    def send(self, here: Path, folder: str) -> None:
        """Copies what is in the folder `here` into that one there, and deletes nothing."""
        self._rsync(["-rlt", f"{here}/", f"{self.site.ssh}:{folder}/"])

    def bring(self, names: Sequence[str], folder: str, here: Path) -> None:
        """Copies these files of that folder into `here`. Each arrives whole or not at all, with
        the time it was last changed there."""
        if names:
            here.mkdir(parents=True, exist_ok=True)
            there = f"{self.site.ssh}:{folder}/"
            line = ["-t", "--ignore-missing-args", "--files-from=-", there, f"{here}/"]
            self._rsync(line, names)

    def _rsync(self, line: Sequence[str], names: Sequence[str] = ()) -> None:
        silent = (f"--timeout={SILENT_S}",) if self.unattended else ()
        done = subprocess.run(
            [found("rsync"), *silent, "-e", " ".join(self._ssh), *line],
            input="".join(f"{name}\n" for name in names).encode(),
            capture_output=True,
            check=False,
        )
        if done.returncode not in (0, _VANISHED):
            raise UnreachableError(f"{self.site.name}: {_last(done.stderr)}")


def _last(said: bytes | None) -> str:
    """The last few lines of an error, on one."""
    told = (said or b"").decode(errors="replace").splitlines()
    lines = [line.strip() for line in told if line.strip()]
    return " / ".join(lines[-3:])
