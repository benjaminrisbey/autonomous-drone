"""Has `kill` end a program as Ctrl-C does.

Without this Python would stop where it stands, and what it had started, such as an ffmpeg that
waits for video, would live on and keep its port.
"""

import signal


def _asked_to_go(_signal: int, _frame: object) -> None:
    raise KeyboardInterrupt


def leave_when_killed() -> None:
    signal.signal(signal.SIGTERM, _asked_to_go)
