"""Long calculations, in a process of their own beside a program that may be flying.

In the program itself they would hold up the pilot, however many processors there are, because
Python runs one thread at a time. In a simulated flight, a frame's sticks took four times as long
while the delay of the hover before was being worked out, up to 0.18 s. While torch compiled a
rehearsal, a frame once took 2.8 s. The radio switches the motors off after 0.1 s without sticks.
"""

import multiprocessing
import os
import pickle
import signal
import sys
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess

import torch

GIVES_WAY = 10  # how much less urgent it is than a pilot, of at most 19


def aside[**P, R](work: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """What work(*args, **kwargs) returns. The calling thread waits for it, and the others don't
    notice. `work` has to be a function that can be imported."""
    # Not a fork, which would take the locks of a flying program's threads along. And torch shares
    # the tensors in what multiprocessing itself pickles, which takes both processes to stay.
    context = multiprocessing.get_context("spawn")
    here, there = context.Pipe(duplex=False)
    process = context.Process(
        target=_run,
        args=(there, pickle.dumps((work, args, kwargs))),
        name="aside",
        daemon=True,  # it ends when the program does
    )
    process.start()
    there.close()  # so that its end is noticed here
    try:
        answer, trouble = pickle.loads(here.recv_bytes())  # noqa: S301 (our own process)
    except EOFError:
        process.join()
        raise RuntimeError(f"its process ended with code {process.exitcode}") from None
    finally:
        here.close()
    process.join()
    if trouble:
        raise RuntimeError(trouble)
    return answer


def _leave_with(program: BaseProcess) -> None:
    """Also if it was killed, and couldn't end this process first."""
    program.join()
    os._exit(1)


def _run(there: Connection, told: bytes) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the program, which then ends this
    if program := multiprocessing.parent_process():
        threading.Thread(target=_leave_with, args=(program,), daemon=True).start()
    if sys.platform != "win32":
        os.nice(GIVES_WAY)
    torch.set_num_threads(1)
    try:
        work, args, kwargs = pickle.loads(told)  # noqa: S301 (our own program)
        answer = work(*args, **kwargs)
    except Exception as error:
        there.send_bytes(pickle.dumps((None, f"{type(error).__name__}: {error}")))
        raise  # the program knows what went wrong, and the terminal also where
    there.send_bytes(pickle.dumps((answer, "")))
