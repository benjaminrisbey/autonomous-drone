"""A sending process that waits longer for its pilot, for tests on a machine that may be busy.

It has to be a module of its own, without torch, because that process imports it when it starts."""

from air65.hardware import radio

PATIENT_S = 5.0


def run(*args) -> None:
    radio.STALE_S = PATIENT_S  # only here: every process has a `radio` of its own
    radio._run(*args)  # noqa: SLF001
