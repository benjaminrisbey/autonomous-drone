"""What a training saves beside its log: the file it can go on from, and its pilot. They are read
on the processor: nothing here goes near the graphics card."""

import hashlib
import pickle
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from . import lessons

# What reading a file that is missing, cut short or not from a training can raise.
UNREADABLE = (
    OSError,
    RuntimeError,
    EOFError,
    ValueError,
    pickle.UnpicklingError,
    zipfile.BadZipFile,
)


@dataclass(frozen=True, eq=False)  # each is only itself, so that what is known of it can be kept
class Progress:
    """What a progress file says of its training."""

    settings: dict[str, Any] = field(default_factory=dict)  # each by its name, as lessons.flat()
    updates: int | None = None
    elapsed_s: float | None = None
    told: Any = None  # the settings as they are saved


def progress(path: Path) -> Progress | None:
    """What ppo.save_progress or a detector's training wrote there, or None if it cannot be read."""
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
    except UNREADABLE:
        return None
    if not isinstance(saved, dict):
        return None
    told = as_saved = saved.get("settings")
    if isinstance(told, str):
        try:
            told = lessons.read(told)
        except ValueError:
            told = [told]
    updates, elapsed = saved.get("updates"), saved.get("elapsed_s")
    return Progress(
        lessons.flat(told) if told is not None else {},
        int(updates) if isinstance(updates, (int, float)) else None,
        float(elapsed) if isinstance(elapsed, (int, float)) else None,
        as_saved,
    )


def fingerprint(path: Path) -> str | None:
    """The SHA-256 of a file, by which a copy of it is known again. None if it is not there. A
    file is read again only once it has changed."""
    try:
        told = path.stat()
        changed = (told.st_mtime_ns, told.st_size)
        known = _fingerprints.get(path)
        if known is None or known[0] != changed:
            known = _fingerprints[path] = (changed, hashlib.sha256(path.read_bytes()).hexdigest())
    except OSError:
        return None
    return known[1]


# Of each file that was asked for: when it last changed and how long it was then, and its SHA-256.
_fingerprints: dict[Path, tuple[tuple[int, int], str]] = {}


def shapes(pilot: Path) -> dict[str, tuple[int, ...]] | None:
    """The size of every table of numbers in a saved pilot, by its name, or None if it cannot be
    read."""
    try:
        saved = torch.load(pilot, map_location="cpu", weights_only=True)
    except UNREADABLE:
        return None
    if not isinstance(saved, dict):
        return None
    return {name: tuple(table.shape) for name, table in saved.items() if hasattr(table, "shape")}
