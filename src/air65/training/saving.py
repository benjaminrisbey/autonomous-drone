"""Saving what a training has reached, so that being interrupted can't spoil it."""

from pathlib import Path

import torch


def write_whole(what: dict, path: Path) -> None:
    """Saves beside the file first, so that a crash can't leave half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    torch.save(what, part)
    part.replace(path)
