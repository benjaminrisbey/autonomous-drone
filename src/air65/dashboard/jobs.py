"""Flights that the screens ask for: a replay of a pilot, or where its drones crash.

Each is flown by `air65 fly-again` in a program of its own, on the processor and at low priority,
one at a time. What it makes is kept in a folder of the dashboard's own under the fingerprint of
the pilot's file, so that each is made once. Nothing here uses the graphics card, and nothing is
written into a folder of runs.
"""

import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .saved import fingerprint

KINDS = {"replay": ".html", "places": ".json"}  # what can be asked for, and the file it makes
FLY_AGAIN = (sys.executable, "-m", "air65", "fly-again")  # the program that flies one
SAID = 12  # lines kept of what a flight printed, to say why it failed


@dataclass
class Job:
    """One flight that was asked for."""

    kind: str
    pilot: Path
    circuit: str
    out: Path
    began: float | None = None  # seconds since 1970; None while it waits its turn
    share: float = 0.0  # how far it is, from 0 to 1
    error: str = ""  # why it failed, once it has


class Jobs:
    """Has flights made and knows how far each is. `program` flies one: it is given the kind of
    flight, the pilot's file, the track and where to keep what it makes."""

    def __init__(self, kept: Path, program: Sequence[str] = FLY_AGAIN) -> None:
        self.kept, self.program = kept, tuple(program)
        self._waiting: list[Job] = []
        self._making: Job | None = None
        self._failed: dict[Path, Job] = {}
        self._turn = threading.Condition()
        self._program: subprocess.Popen[str] | None = None
        self._worker: threading.Thread | None = None
        self._closed = False

    def out(self, kind: str, pilot: Path, circuit: str) -> Path | None:
        """Where that flight of that pilot is kept, or None if the pilot's file is not there."""
        mark = fingerprint(pilot)
        return self.kept / f"{mark[:16]}-{circuit}{KINDS[kind]}" if mark else None

    def made(self, kind: str, pilot: Path) -> list[Path]:
        """Every flight of that kind that is kept of that pilot's file."""
        mark = fingerprint(pilot)
        return sorted(self.kept.glob(f"{mark[:16]}-*{KINDS[kind]}")) if mark else []

    def ask(self, kind: str, pilot: Path, circuit: str) -> bool:
        """Has that flight made, unless it is made already, being made or waiting its turn.
        False if the pilot's file is not there."""
        out = self.out(kind, pilot, circuit)
        if out is None:
            return False
        with self._turn:
            known = [job.out for job in (*self._waiting, self._making) if job]
            if not out.exists() and out not in known and not self._closed:
                self._failed.pop(out, None)
                self._waiting.append(Job(kind, pilot, circuit, out))
                if self._worker is None:
                    self._worker = threading.Thread(target=self._work, name="flights", daemon=True)
                    self._worker.start()
                self._turn.notify()
        return True

    def state(self, kind: str, pilot: Path, circuit: str) -> dict[str, Any]:
        """How far that flight is: "none" was never asked for, then "waiting", "making" with its
        share, and "made" with its file, or "failed" with why."""
        out = self.out(kind, pilot, circuit)
        if out is None:
            return {"state": "none"}
        with self._turn:
            making, failed = self._making, self._failed.get(out)
            if making and making.out == out:
                return {"state": "making", "share": making.share, "began": making.began}
            if any(job.out == out for job in self._waiting):
                return {"state": "waiting"}
        if out.exists():
            return {"state": "made", "file": out}
        return {"state": "failed", "error": failed.error} if failed else {"state": "none"}

    def making(self) -> Job | None:
        """The flight in the air now, if there is one."""
        return self._making

    def close(self) -> None:
        """Ends the flight in the air, and flies no more."""
        with self._turn:
            self._closed = True
            self._waiting.clear()
            if self._program:
                self._program.terminate()
            self._turn.notify()
        if self._worker:
            self._worker.join()

    def _work(self) -> None:
        while True:
            with self._turn:
                while not self._waiting and not self._closed:
                    self._turn.wait()
                if self._closed:
                    return
                job = self._making = self._waiting.pop(0)
                job.began = time.time()
            job.error = self._fly(job)
            with self._turn:
                self._making = None
                if job.error and not self._closed:
                    self._failed[job.out] = job

    def _fly(self, job: Job) -> str:
        """Runs the program for it and follows what it prints. Why it failed, or nothing if it
        did not."""
        asked = [*self.program, job.kind, str(job.pilot), job.circuit, str(job.out)]
        hidden = os.environ | {"CUDA_VISIBLE_DEVICES": ""}  # it cannot see the graphics card
        try:
            self.kept.mkdir(parents=True, exist_ok=True)
            with subprocess.Popen(
                asked, env=hidden, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            ) as program:
                with self._turn:
                    self._program = program
                    if self._closed:  # close() came before it could know of this program
                        program.terminate()
                said = self._follow(job, program)
        except OSError as error:
            return str(error)
        finally:
            self._program = None
        return "" if program.returncode == 0 else "\n".join(said) or "it ended without a word"

    @staticmethod
    def _follow(job: Job, program: subprocess.Popen[str]) -> list[str]:
        """Keeps job.share up to date. What else the program printed, its last lines."""
        said: list[str] = []
        for line in program.stdout or ():
            try:
                job.share = min(max(float(line), 0.0), 1.0)
            except ValueError:
                said = [*said, line.rstrip()][-SAID:]
        return said
