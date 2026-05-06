"""Tests for pipeline.ingest — Step 5."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def _make_video(path: Path, fps: int = 30, duration_sec: int = 2) -> Path:
    """Synthesize a BGR video at *path* using OpenCV VideoWriter."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w, h = 320, 240
    out = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    total_frames = fps * duration_sec
    for i in range(total_frames):
        # Simple gradient frame so frames are non-trivial
        val = int(255 * i / total_frames)
        frame = np.full((h, w, 3), val, dtype=np.uint8)
        out.write(frame)
    out.release()
    return path


@pytest.fixture()
def synthetic_video(tmp_path: Path) -> Path:
    return _make_video(tmp_path / "test_video.mp4", fps=30, duration_sec=2)


def test_iter_frames_count_and_timestamps(synthetic_video: Path) -> None:
    from pokemon_recorder.pipeline.ingest import iter_frames

    frames = list(iter_frames(synthetic_video, target_fps=4.0))

    # Expect roughly 8 frames (2 s × 4 fps), allow 6–10 for seek slack
    assert 6 <= len(frames) <= 10, f"Expected 6–10 frames, got {len(frames)}"

    timestamps = [ts for _, ts, _ in frames]

    # All timestamps in [0, 2] s
    assert all(0.0 <= ts <= 2.1 for ts in timestamps), f"Timestamps out of range: {timestamps}"

    # Monotonically non-decreasing
    for a, b in zip(timestamps, timestamps[1:]):
        assert b >= a, f"Non-monotonic timestamps: {a} > {b}"

    # BGRs are ndarrays
    for _, _, bgr in frames:
        assert isinstance(bgr, np.ndarray)
        assert bgr.ndim == 3
        assert bgr.shape[2] == 3


def test_iter_window_count_and_range(synthetic_video: Path) -> None:
    from pokemon_recorder.pipeline.ingest import iter_window

    frames = list(iter_window(synthetic_video, 1.0, 2.0, target_fps=None))

    # At 30 fps for 1 second, expect roughly 25–35 frames
    assert 20 <= len(frames) <= 35, f"Expected 25–35 frames in window, got {len(frames)}"

    for _, ts, bgr in frames:
        assert 0.9 <= ts <= 2.1, f"Timestamp {ts} outside [1.0, 2.0]"
        assert isinstance(bgr, np.ndarray)


def test_iter_frames_and_window_share_absolute_indices(synthetic_video: Path) -> None:
    """Regression: iter_frames and iter_window must yield indices in the same
    coordinate system (absolute, derived from timestamp × fps).

    Pre-fix, PyAV's iter_window restarted ``frame_index`` at 0 after seek so the
    indices were window-relative.  The CLI's pass-2 path intersects pass-1's
    sub-sampled frame_indices with iter_window's per-frame yields; if the two
    use different coordinate systems the intersection is empty and downstream
    OCR runs over zero frames → 0 turns extracted.
    """
    from pokemon_recorder.pipeline.ingest import iter_frames, iter_window

    pass1 = [(idx, ts) for idx, ts, _ in iter_frames(synthetic_video, target_fps=4.0)
             if 1.0 <= ts <= 1.5]
    assert pass1, "iter_frames produced no samples in test window"

    window_idxs = {idx for idx, _, _ in iter_window(synthetic_video, 0.95, 1.55, target_fps=None)}
    overlap = [i for i, _ in pass1 if i in window_idxs]
    assert overlap == [i for i, _ in pass1], (
        f"pass-1 indices not all covered by iter_window: pass1={pass1} window_idxs={sorted(window_idxs)[:10]}"
    )


def test_probe(synthetic_video: Path) -> None:
    from pokemon_recorder.pipeline.ingest import probe

    info = probe(synthetic_video)

    assert abs(info.fps - 30) <= 1, f"Expected fps ~30, got {info.fps}"
    assert info.duration_seconds > 0
    assert info.resolution[0] > 0 and info.resolution[1] > 0
    assert info.path == str(synthetic_video.resolve())
    assert info.downloaded_from is None
