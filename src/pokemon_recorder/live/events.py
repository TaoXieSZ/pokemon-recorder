"""Cross-thread event types passed between Capture / OCR / Overlay.

Events are plain dataclasses — they cross Qt thread boundaries via
``pyqtSignal(object)``, so they must be picklable / hashable in spirit
(no live cv2 captures, no PyQt widgets).

The actual signal plumbing lives on consumer widgets (overlay subscribes
to the worker's signals directly via Qt's queued connection).  This file
just defines the *shape* of payloads so all three layers agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CaptureStarted:
    description: str  # e.g. "device 1 (1920x1080 @ 60.0fps)"


@dataclass(frozen=True)
class CaptureFailed:
    reason: str


@dataclass(frozen=True)
class BattleStarted:
    """First BATTLE_TURN frame observed since startup or last reset."""

    frame_index: int
    timestamp: float


@dataclass(frozen=True)
class BattleEnded:
    """A run of BATTLE_RESULT frames was observed (likely winner screen)."""

    frame_index: int
    timestamp: float
    winner: str | None = None  # "player1" / "player2" / None when undetermined


@dataclass(frozen=True)
class TurnEmitted:
    """One completed turn window from the OCR pipeline.

    The payload mirrors ``Turn.model_dump()`` shape so the overlay can
    reuse the same renderer it uses for offline reports — keep it as a
    plain dict to avoid pulling pydantic into the UI thread.
    """

    turn: dict[str, Any] = field(default_factory=dict)
