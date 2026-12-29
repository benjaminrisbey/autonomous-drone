"""Everything the ground station noticed, line by line in one file.

A thread of its own writes it, as a disk that is slow for a tenth of a second would else hold up the
sticks of a flight.
"""

import logging
import queue
import sys
from collections.abc import Callable
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from typing import override


class _File(RotatingFileHandler):
    """Says once why it can't be written, and leaves it at that."""

    def __init__(self, path: Path, most_bytes: int, trouble: Callable[[str], None]) -> None:
        super().__init__(path, maxBytes=most_bytes, backupCount=1, encoding="utf-8", delay=True)
        self.trouble, self.told = trouble, False

    @override
    def handleError(self, record: logging.LogRecord) -> None:
        if not self.told:
            self.told = True
            self.trouble(str(sys.exc_info()[1]))


class Journal:
    def __init__(self, path: Path, most_bytes: int, trouble: Callable[[str], None]) -> None:
        """Once there are `most_bytes` in it, it becomes the old one and a new one is begun.
        `trouble` is told why it can't be written, if so."""
        waiting: queue.SimpleQueue[logging.LogRecord] = queue.SimpleQueue()
        self._log = logging.Logger("station")
        self._log.addHandler(QueueHandler(waiting))
        self._file = _File(path, most_bytes, trouble)
        self._listener = QueueListener(waiting, self._file)
        self._runs = False

    def start(self) -> None:
        self._listener.start()
        self._runs = True

    def write(self, line: str) -> None:
        self._log.info("%s", line)

    def stop(self) -> None:
        """Waits until all is on the disk. One that doesn't run is left as it is: the station is
        closed when its program ends, and once more as Python leaves."""
        if not self._runs:
            return
        self._runs = False
        self._listener.stop()
        self._file.close()
