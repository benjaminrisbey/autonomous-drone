"""Runs one training on a cluster's machine. Jobs that `air65 cluster` sends start it, not people.

A job there may only take so long. A little before its time is up the scheduler tells it. Then the
training is ended, which loses at most the ten seconds since it last saved, and the job asks to be
put in the queue again, to go on with --resume.

Where time costs money there is no such queue. There --most-hours ends a training for good.
"""

import argparse
import contextlib
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType

from air65.version import SENT_CODE

from .record import ENDING, FAILED, FINISHED, RUNNING, RUNS, STOPPED, WAITING, Record
from .telling import telling

AIR65 = (sys.executable, "-u", "-m", "air65")
TIME_IS_UP = signal.SIGUSR1  # what the scheduler is asked to say so with
CARD_EVERY_S = 30
COUNT_EVERY_S = 30.0  # how often the time it has trained is written down
CARD = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,name"


@dataclass(frozen=True)
class Job:
    """One start of one training."""

    name: str
    job: str  # the scheduler's name for it
    again: Sequence[str] = ()  # the command that puts this job in the queue again
    most_starts: int = 1
    most_s: float = math.inf  # that it may train, in all of its starts together
    runs: Path = Path(RUNS)
    program: Sequence[str] = AIR65

    def run(self) -> int:
        """Starts the training or goes on with it, and returns what the job should end with."""
        record = Record.read((self.runs / f"{self.name}{ENDING}").read_text(encoding="utf-8"))
        if record.state == FINISHED:
            return 0
        record.state, record.why, record.tries = RUNNING, "", record.tries + 1
        record.job, record.node, record.began = self.job, socket.gethostname(), time.time()
        record.save(self.runs)
        with telling(self.name, self.runs):
            return self._through(record)

    def _through(self, record: Record) -> int:
        """Trains, and writes down how that ended."""
        code, told = self._train(record)
        if code == 0:
            record.state = FINISHED
        elif told is None and record.trained_s >= self.most_s:
            record.state = STOPPED
            record.why = f"it has trained for {self.most_s / 3600:g} h, the most it was allowed"
        elif told == TIME_IS_UP:
            return self._go_on_later(record)
        elif told is not None:
            record.state, record.why = STOPPED, "it was ended there"
        else:
            record.state, record.why = FAILED, _why(code)
        record.save(self.runs)
        return 0 if code == 0 else 1

    def _train(self, record: Record) -> tuple[int, int | None]:
        """Trains until it is through, a signal comes or it has had its time. Returns what the
        program ended with, and the signal."""
        told: int | None = None
        training: subprocess.Popen[bytes] | None = None

        def end(number: int, _: FrameType | None) -> None:
            nonlocal told
            told = number
            if training:
                training.terminate()

        for number in (TIME_IS_UP, signal.SIGTERM):
            signal.signal(number, end)
        out = self.runs / f"{self.name}.pt"
        line = (*self.program, *record.command, f"--out={out}", "--resume")
        with out.with_suffix(".log").open("ab") as log, self._watched_card():
            knows = os.environ | ({SENT_CODE: record.code} if record.code else {})
            training = subprocess.Popen(line, stdout=log, stderr=subprocess.STDOUT, env=knows)
            if told is not None:  # it came before there was anything to end
                training.terminate()
            before, start = record.trained_s, time.monotonic()
            while True:
                left = max(self.most_s - record.trained_s, 0.0)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    training.wait(min(COUNT_EVERY_S, left))
                record.trained_s = before + time.monotonic() - start
                if training.returncode is not None:
                    return training.returncode, told
                if record.trained_s >= self.most_s:
                    training.terminate()
                    return training.wait(), told
                record.save(self.runs)

    @contextlib.contextmanager
    def _watched_card(self) -> Generator[None]:
        """Keeps in NAME.card how busy the graphics card is, for the dashboard."""
        asks = shutil.which("nvidia-smi")
        if not asks:
            yield
            return
        ours = os.environ.get("CUDA_VISIBLE_DEVICES")  # a machine may have more than this job's
        which = ["-i", ours] if ours else []
        how = [f"--query-gpu={CARD}", "--format=csv,noheader,nounits", "-l", str(CARD_EVERY_S)]
        with (self.runs / f"{self.name}.card").open("ab") as kept:
            asking = subprocess.Popen([asks, *which, *how], stdout=kept, stderr=subprocess.DEVNULL)
            try:
                yield
            finally:
                # A card that has failed can hold it so that nothing ends it. The job goes on.
                asking.kill()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    asking.wait(5)

    def _go_on_later(self, record: Record) -> int:
        """Back into the queue, unless it has been there too often."""
        if record.tries >= self.most_starts:
            record.state = STOPPED
            record.why = f"not through after {record.tries} starts, as many as most_starts allows"
            record.save(self.runs)
            return 1
        # Written first: the scheduler may end this job as soon as it is asked.
        record.state, record.why = WAITING, "its time was up, so it goes on in another job"
        record.save(self.runs)
        # What is asked for ends every program of this job, and so also the one that asks. Both of
        # them hold out until it has its answer.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        asked = subprocess.run(self.again, capture_output=True, text=True, check=False)
        if asked.returncode == 0:
            return 0
        print(asked.stderr, file=sys.stderr, flush=True)
        record.state = STOPPED
        record.why = "its time was up, and the cluster won't queue it again: send the batch again"
        record.save(self.runs)
        return 1


def _why(code: int) -> str:
    if code >= 0:
        return f"the program ended with {code}: its log says why"
    name = signal.Signals(-code).name
    hint = ", which is what happens when a job uses more memory than it asked for"
    return f"the program was ended by {name}{hint if -code == signal.SIGKILL else ''}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", help="of the training, as in its NAME.job")
    parser.add_argument("--job", required=True, help="what the scheduler calls this job")
    parser.add_argument("--again", default="", help="the command that queues this job again")
    parser.add_argument("--most-starts", type=int, default=1, help="that --again is good for")
    parser.add_argument("--most-hours", type=float, default=math.inf, help="of training in all")
    args = parser.parse_args()
    again, most_s = shlex.split(args.again), args.most_hours * 3600
    sys.exit(Job(args.name, args.job, again, args.most_starts, most_s).run())


if __name__ == "__main__":
    main()
