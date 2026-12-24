"""Saving what a training has reached, so that being interrupted can't spoil it."""

from pathlib import Path
from typing import Any

import torch


def write_whole(what: dict[str, Any], path: Path) -> None:
    """Saves beside the file first, so that a crash can't leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    torch.save(what, part)
    part.replace(path)


def new_name(out: Path) -> None:
    """Raises if there is anything of a training under this name, which a new one would destroy."""
    for left in (out, out.with_suffix(".progress")):
        if left.exists():
            raise FileExistsError(
                f"{left} is from an earlier training. Go on with that one with --resume, or give "
                "this one another name with --out."
            )
