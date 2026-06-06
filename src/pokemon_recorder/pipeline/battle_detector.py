"""Battle boundary state machine — groups frames into BattleSegments.

Transitions:
  IDLE → TEAM_PREVIEW → IN_BATTLE → RESULT → IDLE

A simple debounce window (N=3) prevents single misclassified frames from
breaking an active battle segment.
"""

from __future__ import annotations

from collections import deque
from enum import Enum, auto
from typing import Iterable

from pydantic import BaseModel

from pokemon_recorder.pipeline.frame_classifier import FrameClass

__all__ = ["BattleSegment", "detect"]

_DEBOUNCE_N = 3  # frames in the majority window
_RESULT_DRAIN = 3  # consecutive non-RESULT frames before we close the segment


class BattleSegment(BaseModel):
    """A contiguous segment of frames identified as a single battle."""

    start_frame: int
    end_frame: int
    team_preview_frames: list[int] = []
    result_frames: list[int] = []


class _State(Enum):
    IDLE = auto()
    TEAM_PREVIEW = auto()
    IN_BATTLE = auto()
    RESULT = auto()


def _majority(window: deque[FrameClass]) -> FrameClass:
    """Return the most common class in *window*."""
    from collections import Counter

    if not window:
        return "OTHER"
    return Counter(window).most_common(1)[0][0]


def detect(
    classifications: Iterable[tuple[int, FrameClass, float]],
) -> list[BattleSegment]:
    """Convert a stream of ``(frame_index, FrameClass, confidence)`` triples
    into a list of :class:`BattleSegment` objects.

    The debounce window (size ``_DEBOUNCE_N``) suppresses single-frame noise
    inside an active battle: a lone ``OTHER`` or misclassified frame will not
    split the segment.
    """
    segments: list[BattleSegment] = []
    state = _State.IDLE

    team_preview_frames: list[int] = []
    result_frames: list[int] = []
    start_frame: int = 0
    last_active_frame: int = 0
    non_result_streak: int = 0

    # Sliding window for debounce
    window: deque[FrameClass] = deque(maxlen=_DEBOUNCE_N)

    def _finalize(end: int) -> None:
        nonlocal team_preview_frames, result_frames, start_frame
        segments.append(
            BattleSegment(
                start_frame=start_frame,
                end_frame=end,
                team_preview_frames=list(team_preview_frames),
                result_frames=list(result_frames),
            )
        )
        team_preview_frames = []
        result_frames = []

    for frame_index, cls, _conf in classifications:
        window.append(cls)
        smoothed = _majority(window) if len(window) == _DEBOUNCE_N else cls

        if state == _State.IDLE:
            if cls == "TEAM_PREVIEW":
                team_preview_frames.append(frame_index)
                state = _State.TEAM_PREVIEW

        elif state == _State.TEAM_PREVIEW:
            if cls == "TEAM_PREVIEW":
                team_preview_frames.append(frame_index)
            elif cls in ("ACTION_SELECT", "BATTLE_TURN"):
                start_frame = frame_index
                last_active_frame = frame_index
                state = _State.IN_BATTLE
            elif smoothed == "IDLE":
                # Preview ended without a battle starting
                team_preview_frames = []
                state = _State.IDLE

        elif state == _State.IN_BATTLE:
            if cls == "BATTLE_RESULT":
                last_active_frame = frame_index
                non_result_streak = 0
                result_frames.append(frame_index)
                state = _State.RESULT
            elif smoothed != "IDLE":
                # Debounce: tolerate noise inside the battle
                if cls in ("ACTION_SELECT", "BATTLE_TURN", "BATTLE_RESULT", "TEAM_PREVIEW"):
                    last_active_frame = frame_index
            else:
                # Smoothed class is IDLE — battle ended unexpectedly
                _finalize(last_active_frame)
                state = _State.IDLE

        elif state == _State.RESULT:
            if cls == "BATTLE_RESULT":
                last_active_frame = frame_index
                non_result_streak = 0
                result_frames.append(frame_index)
            else:
                non_result_streak += 1
                if non_result_streak >= _RESULT_DRAIN:
                    _finalize(last_active_frame)
                    state = _State.IDLE
                    # If this frame starts a new preview chain, handle it
                    if cls == "TEAM_PREVIEW":
                        team_preview_frames.append(frame_index)
                        state = _State.TEAM_PREVIEW

    # End-of-stream flush
    if state in (_State.IN_BATTLE, _State.RESULT):
        _finalize(last_active_frame)

    return segments
