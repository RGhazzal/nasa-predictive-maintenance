"""Purpose: Provide consistent CLI progress and status reporting.
Functionality: Print semantic, optionally colored messages and elapsed time.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field

_COLORS = {
    "INFO": "\033[36m",
    "SUCCESS": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
}
_RESET = "\033[0m"


def status(level: str, message: str, *, stream=None) -> None:
    """Purpose: Display a status event. Functionality: Respect TTY and NO_COLOR."""
    level = level.upper()
    if level not in _COLORS:
        raise ValueError(f"Unsupported status level: {level}")
    destination = stream if stream is not None else (sys.stderr if level == "ERROR" else sys.stdout)
    use_color = (
        bool(getattr(destination, "isatty", lambda: False)()) and "NO_COLOR" not in os.environ
    )
    prefix = f"[{level}]"
    if use_color:
        prefix = f"{_COLORS[level]}{prefix}{_RESET}"
    print(f"{prefix} {message}", file=destination, flush=True)


@dataclass
class Progress:
    """Purpose: Track validation progress. Functionality: Report completed stages and duration."""

    total: int
    label: str = "Tasks"
    completed: int = 0
    started: float = field(default_factory=time.monotonic)

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ValueError("Progress total must be positive")

    def advance(self, message: str) -> None:
        """Purpose: Record one finished task. Functionality: Print accurate counter and time."""
        if self.completed >= self.total:
            raise ValueError("Progress cannot exceed total")
        self.completed += 1
        elapsed = time.monotonic() - self.started
        status(
            "INFO",
            f"[{self.completed}/{self.total}] {self.label}: {message} ({elapsed:.1f}s elapsed)",
        )
