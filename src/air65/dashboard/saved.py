"""What a training saves beside its log: the file it can go on from, and its pilot.

torch wrote them, but here they are read without it: not the numbers in their tables, only what is
said beside them. So this is quick however large they are, and the site on the internet can do it on
a small server.
"""

import hashlib
import math
import pickle
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, override

from . import lessons

# What reading a file that is missing, cut short or not from a training can raise.
UNREADABLE = (
    OSError,
    EOFError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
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


class Table(NamedTuple):
    """A table of numbers that is saved, without the numbers."""

    shape: tuple[int, ...]


def _table(_numbers: Any, _offset: int, size: tuple[int, ...], *_: Any) -> Table:
    return Table(tuple(size))


def _parameter(table: Table, *_: Any) -> Table:
    return table


class _Words(pickle.Unpickler):
    """Reads what torch.save() wrote. It knows only the few things that are in such a file, so that
    no file can have any other code run."""

    KNOWN = {  # noqa: RUF012
        ("collections", "OrderedDict"): OrderedDict,  # a dict could not hold what torch adds
        ("torch._utils", "_rebuild_tensor_v2"): _table,
        ("torch._utils", "_rebuild_parameter"): _parameter,
        ("torch", "Size"): tuple,
    }

    @override
    def find_class(self, module: str, name: str) -> Any:
        if module == "torch" and name.endswith("Storage"):
            return None  # which kind of numbers they are
        try:
            return self.KNOWN[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"{module}.{name} is not expected here") from None

    @override
    def persistent_load(self, pid: Any) -> None:
        """Leaves the numbers where they are."""


def _read(path: Path) -> Any:
    with zipfile.ZipFile(path) as whole:
        words = next(name for name in whole.namelist() if name.endswith("/data.pkl"))
        with whole.open(words) as file:
            return _Words(file).load()


def progress(path: Path) -> Progress | None:
    """What ppo.save_progress or a detector's training wrote there, or None if it cannot be read."""
    try:
        saved = _read(path)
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
    updates, elapsed = _number(saved.get("updates")), _number(saved.get("elapsed_s"))
    return Progress(
        lessons.flat(told) if told is not None else {},
        None if updates is None else int(updates),
        elapsed,
        as_saved,
    )


def _number(told: Any) -> float | None:
    return float(told) if isinstance(told, int | float) and math.isfinite(told) else None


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
