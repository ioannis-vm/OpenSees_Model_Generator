"""Shared structured CLI failures for native OSMG commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

EXIT_INPUT = 2
EXIT_IO = 3
EXIT_SOLVER = 4
EXIT_INTERNAL = 5


class CommandError(Exception):
    """A CLI failure with a stable machine-readable kind and exit status."""

    def __init__(
        self, kind: str, message: str, status: int, details: object = None
    ) -> None:
        """Initialize a structured command failure."""
        super().__init__(message)
        self.kind = kind
        self.status = status
        self.details = details


@dataclass(frozen=True)
class CommandOutcome:
    """A JSON command response that may report useful partial results."""

    payload: dict[str, Any]
    exit_status: int = 0
