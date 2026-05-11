"""CaptureSource source-file path — the offline regression seam.

The live path's correctness on a real capture card is checked manually
(hardware loop). This test pins the source-file mode used by
``--source-file`` so we can keep iterating on the streaming OCR without
plugging in hardware every time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


pytest.importorskip("PyQt6", reason="live module imports PyQt6")


def _write_short_mp4(path: Path, *, frames: int = 30, fps: int = 15) -> None:
    """Write a tiny synthetic mp4 to *path* (color ramp; no audio)."""
    import cv2

    h, w = 64, 96
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    try:
        for i in range(frames):
            frame = np.full((h, w, 3), (i * 6) % 256, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_capture_source_file_yields_frames(tmp_path: Path) -> None:
    from pokemon_recorder.live.capture import CaptureSource

    target = tmp_path / "synth.mp4"
    _write_short_mp4(target, frames=12, fps=15)

    src = CaptureSource(source_file=target)
    src.open()
    try:
        w, h = src.resolution()
        assert (w, h) == (96, 64)
        assert src.fps() > 0

        seen = 0
        while True:
            frame = src.read()
            if frame is None:
                break
            idx, ts, bgr = frame
            assert bgr.shape == (64, 96, 3)
            assert ts >= 0.0
            seen += 1
        assert seen >= 10, f"expected ~12 frames, got {seen}"
    finally:
        src.release()


def test_capture_source_start_seconds_skips_ahead(tmp_path: Path) -> None:
    from pokemon_recorder.live.capture import CaptureSource

    target = tmp_path / "synth.mp4"
    _write_short_mp4(target, frames=60, fps=30)  # 2 seconds of content

    src = CaptureSource(source_file=target, start_seconds=1.0)
    src.open()
    try:
        first = src.read()
        assert first is not None
        idx, ts, _ = first
        # CAP_PROP_POS_MSEC after seek typically lands on the next keyframe;
        # we just want it past the start mark, not at frame 0.
        assert ts >= 0.9, f"expected start near 1s, got ts={ts}"
    finally:
        src.release()


def test_capture_source_rejects_double_init() -> None:
    from pokemon_recorder.live.capture import CaptureSource

    with pytest.raises(ValueError):
        CaptureSource()
    with pytest.raises(ValueError):
        CaptureSource(device_index=0, source_file="/tmp/x.mp4")


def test_capture_source_missing_file_raises(tmp_path: Path) -> None:
    from pokemon_recorder.live.capture import CaptureSource

    src = CaptureSource(source_file=tmp_path / "nope.mp4")
    with pytest.raises(FileNotFoundError):
        src.open()
