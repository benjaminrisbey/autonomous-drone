"""The file that says where a real track's pipe joints stand, once someone has measured them."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class Measured:
    circuit: str
    joints: Tensor  # (j, 3), in the order that the plan has them, m north, east and down
    off_m: float  # typical error of a place, in each direction
    path: Path | None = None  # the file

    @classmethod
    def read(cls, path: Path) -> "Measured":
        told = tomllib.loads(path.read_text(encoding="utf-8"))
        return cls(told["circuit"], torch.tensor(told["joints"]), told["off_m"], path)

    def save(self, path: Path) -> None:
        places = (", ".join(f"{x:.4f}" for x in place) for place in self.joints.tolist())
        path.write_text(
            "# Written by `air65 measuring`, or after a flight. Metres north, east and down.\n"
            f'circuit = "{self.circuit}"\noff_m = {self.off_m:.4f}\njoints = [\n'
            + "".join(f"  [{place}],\n" for place in places)
            + "]\n",
            encoding="utf-8",
        )
