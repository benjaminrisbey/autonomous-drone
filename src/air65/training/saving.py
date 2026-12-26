"""Saving what a training has reached, so that being interrupted can't spoil it."""

import contextlib
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import torch
from torch import nn


@contextlib.contextmanager
def alone(out: Path) -> Generator[None]:
    """For as long as this training runs, no other can save to the same name. The lock goes with
    the program, however that ends, so none is ever left behind."""
    if os.name != "posix":
        yield
        return
    import fcntl

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".lock").open("w") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FileExistsError(f"another training is saving to {out}") from None
        except OSError:
            pass  # a cluster's file system may have no locks
        yield


def write_whole(what: dict[str, Any], path: Path) -> None:
    """Saves beside the file first, so that neither a crash nor a power cut leaves half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")  # another program may save here too
    with part.open("wb") as file:
        torch.save(what, file)
        file.flush()
        os.fsync(file.fileno())
    part.replace(path)


def save_weights(network: nn.Module, path: Path) -> None:
    """For its load(). Weights that are no numbers are never written over good ones."""
    weights = {name: weight.cpu() for name, weight in network.state_dict().items()}
    if not all(weight.isfinite().all() for weight in weights.values()):
        raise FloatingPointError(f"the training broke down; {path} is from before that")
    write_whole(weights, path)


def new_name(out: Path) -> None:
    """Raises if there is anything of a training under this name, which a new one would destroy."""
    for left in (out, out.with_suffix(".progress")):
        if left.exists():
            raise FileExistsError(
                f"{left} is from an earlier training. Go on with that one with --resume, or give "
                "this one another name with --out."
            )
