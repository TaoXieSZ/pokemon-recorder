"""Tests for pipeline.battle_detector — Step 7."""

from __future__ import annotations

from pokemon_recorder.pipeline.battle_detector import detect


def _make_stream(*entries):
    """Convert shorthand ``(idx, cls, conf)`` tuples into a list."""
    return list(entries)


def test_single_battle_basic() -> None:
    stream = [
        (0, "IDLE", 1.0),
        (10, "TEAM_PREVIEW", 0.9),
        (15, "TEAM_PREVIEW", 0.9),
        (20, "BATTLE_TURN", 0.9),
        (25, "BATTLE_TURN", 0.9),
        (30, "BATTLE_TURN", 0.9),
        (35, "BATTLE_TURN", 0.9),
        (40, "BATTLE_TURN", 0.9),
        (45, "BATTLE_TURN", 0.9),
        (50, "BATTLE_TURN", 0.9),
        (55, "BATTLE_TURN", 0.9),
        (60, "BATTLE_RESULT", 0.9),
        (65, "BATTLE_RESULT", 0.9),
        (70, "IDLE", 0.9),
        (75, "IDLE", 0.9),
        (80, "IDLE", 0.9),
    ]
    segments = detect(stream)
    assert len(segments) == 1, f"Expected 1 segment, got {len(segments)}"
    seg = segments[0]
    assert seg.start_frame == 20, f"start_frame: {seg.start_frame}"
    assert 65 <= seg.end_frame <= 70, f"end_frame: {seg.end_frame}"
    assert seg.team_preview_frames == [10, 15], f"team_preview: {seg.team_preview_frames}"


def test_action_select_preserves_battle_segment() -> None:
    """Move-selection frames are in-battle continuity but not turn OCR frames."""
    stream = [
        (0, "IDLE", 1.0),
        (10, "TEAM_PREVIEW", 0.9),
        (20, "ACTION_SELECT", 0.9),
        (30, "BATTLE_TURN", 0.9),
        (40, "ACTION_SELECT", 0.9),
        (50, "BATTLE_TURN", 0.9),
        (60, "BATTLE_RESULT", 0.9),
        (65, "BATTLE_RESULT", 0.9),
        (70, "IDLE", 0.9),
        (75, "IDLE", 0.9),
        (80, "IDLE", 0.9),
    ]

    segments = detect(stream)

    assert len(segments) == 1
    assert segments[0].start_frame == 20
    assert 65 <= segments[0].end_frame <= 70


def test_debounce_single_other_inside_battle() -> None:
    """A lone OTHER frame inside a battle must NOT split the segment."""
    stream = [
        (0, "IDLE", 1.0),
        (10, "TEAM_PREVIEW", 0.9),
        (20, "BATTLE_TURN", 0.9),
        (25, "BATTLE_TURN", 0.9),
        (30, "BATTLE_TURN", 0.9),
        (35, "OTHER", 0.4),   # noise
        (40, "BATTLE_TURN", 0.9),
        (45, "BATTLE_TURN", 0.9),
        (50, "BATTLE_RESULT", 0.9),
        (55, "BATTLE_RESULT", 0.9),
        (60, "IDLE", 0.9),
        (65, "IDLE", 0.9),
        (70, "IDLE", 0.9),
    ]
    segments = detect(stream)
    assert len(segments) == 1, f"Debounce failed — got {len(segments)} segments"


def test_two_battles() -> None:
    """Two complete battles produce two non-overlapping segments."""
    stream = [
        (0, "IDLE", 1.0),
        # Battle 1
        (10, "TEAM_PREVIEW", 0.9),
        (20, "BATTLE_TURN", 0.9),
        (30, "BATTLE_TURN", 0.9),
        (40, "BATTLE_RESULT", 0.9),
        (50, "BATTLE_RESULT", 0.9),
        (60, "IDLE", 0.9),
        (65, "IDLE", 0.9),
        (70, "IDLE", 0.9),
        # Battle 2
        (80, "TEAM_PREVIEW", 0.9),
        (90, "BATTLE_TURN", 0.9),
        (100, "BATTLE_TURN", 0.9),
        (110, "BATTLE_RESULT", 0.9),
        (120, "IDLE", 0.9),
        (125, "IDLE", 0.9),
        (130, "IDLE", 0.9),
    ]
    segments = detect(stream)
    assert len(segments) == 2, f"Expected 2 segments, got {len(segments)}"
    s1, s2 = segments
    assert s1.end_frame < s2.start_frame, "Segments overlap"


def test_eof_flush_in_battle() -> None:
    """End-of-stream while IN_BATTLE must still emit a segment."""
    stream = [
        (0, "TEAM_PREVIEW", 0.9),
        (10, "BATTLE_TURN", 0.9),
        (20, "BATTLE_TURN", 0.9),
        (30, "BATTLE_TURN", 0.9),
    ]
    segments = detect(stream)
    assert len(segments) == 1
    assert segments[0].start_frame == 10
