"""Which version of this code is running. Nothing here needs torch."""

import os
import subprocess
from pathlib import Path
from typing import Any

# Where code runs that was sent there without its repository, whoever sent it says here which commit
# that was.
SENT_CODE = "AIR65_CODE"
_PACKAGE = Path(__file__).resolve().parent


def _git(*asked: str) -> str | None:
    """What git says of this code, or None where there is no git or no repository."""
    try:
        said = subprocess.run(
            ["git", *asked], cwd=_PACKAGE, capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return said.stdout.strip() if said.returncode == 0 else None


def version() -> dict[str, Any]:
    """The version of this code: the commit, and whether the code differs from it. None for what
    cannot be told."""
    if code := os.environ.get(SENT_CODE):
        return {"code": code, "changed": False}
    # A copy without a repository may lie in somebody else's, whose commits say nothing of it.
    ours = _git("rev-parse", "--show-toplevel")
    here = ours is not None and Path(ours).resolve() == _PACKAGE.parents[1]
    code = _git("rev-parse", "--short", "HEAD") if here else None
    # Asked without the locks it can do without: for as long as git held one to write down what
    # it found, nobody who commits there at that moment could.
    differs = _git("--no-optional-locks", "status", "--porcelain", "--", ".") if code else None
    return {"code": code, "changed": None if differs is None else bool(differs)}
