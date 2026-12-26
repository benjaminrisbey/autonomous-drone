"""What a settings file says about trainings on Modal, and what its cards cost. See
modal.example.toml. The account is not in it: `modal setup` keeps that in the home folder.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .site import RefusedError, read_toml

# Dollars a second, from https://modal.com/pricing on 2026-12-25: each card, and what goes with it.
CARDS: Mapping[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
}
CORE, GIB = 0.0000131, 0.00000222  # a processor core, and a GiB of memory
MOST_HOURS = 23.0  # Modal ends whatever has taken 24
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]*")


@dataclass(frozen=True)
class ModalSite:
    """How trainings run on Modal, and what they may cost."""

    name: str = "Modal"  # as the dashboard shows it
    card: str = "RTX-PRO-6000"
    cores: float = 1.0
    memory_gib: float = 8.0
    at_once: int = 2  # trainings that may run at the same time
    most_hours: float = 1.0  # that one training may take
    tells: str = ""  # the secret in the account with which a training tells the site of itself
    most_dollars: float = 10.0  # that what is sent together may cost, if all of it takes that long

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise RefusedError(f"name = {self.name!r}: only letters, digits, spaces, - and _")
        if self.card not in CARDS:
            raise RefusedError(f"card = {self.card!r} has to be one of {', '.join(CARDS)}")
        for name in ("cores", "memory_gib", "at_once", "most_hours", "most_dollars"):
            if not getattr(self, name) > 0:
                raise RefusedError(f"{name} has to be more than 0")
        if self.most_hours > MOST_HOURS:
            raise RefusedError(f"most_hours can be {MOST_HOURS:g} at most, as Modal ends the rest")

    @property
    def slug(self) -> str:
        """Its name as a folder."""
        return self.name.lower().replace(" ", "-")

    def dollars(self, seconds: float, card: str = "") -> float:
        """What a training costs that takes this long, without the minute or so before it."""
        return seconds * (CARDS[card or self.card] + self.cores * CORE + self.memory_gib * GIB)

    def check(self, trainings: int) -> float:
        """The most that so many trainings can cost. Refuses if that is more than is allowed."""
        most = trainings * self.dollars(self.most_hours * 3600)
        if most > self.most_dollars:
            raise RefusedError(
                f"{trainings} trainings of up to {self.most_hours:g} h on {self.card} could cost "
                f"${most:.2f}, and most_dollars is ${self.most_dollars:.2f}. Send fewer, give "
                "--hours, or change the settings file"
            )
        return most

    def but(self, card: str | None, hours: float | None) -> "ModalSite":
        """The same with another card or another limit, where one is given."""
        return replace(self, card=card or self.card, most_hours=hours or self.most_hours)

    @classmethod
    def read(cls, path: Path) -> "ModalSite":
        told = read_toml(path)
        kinds = {each.name: type(each.default) for each in fields(cls)}
        if unknown := sorted(set(told) - set(kinds)):
            raise RefusedError(f"{path} says {', '.join(unknown)}, which means nothing here")
        for name, value in told.items():
            kind = kinds[name]
            if type(value) is not kind and not (kind is float and type(value) is int):
                raise RefusedError(f"{path}: {name} = {value!r} should be a {kind.__name__}")
        return cls(**told)
