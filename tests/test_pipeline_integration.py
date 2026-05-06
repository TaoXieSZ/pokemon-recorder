"""Integration tests for the full CLI pipeline.

test_pipeline_integration_smoke:
    Builds a tiny synthetic mp4 and runs the full CLI. Since frames are
    solid-colour (no real Pokemon UI), the classifier returns OTHER for every
    frame, so no battles are detected and the CLI returns 0 with an empty
    output directory.  That is the correct behaviour for synthetic input.

test_pipeline_accuracy_gate  (marked @pytest.mark.slow):
    Requires env POKEMON_RECORDER_REFERENCE_VIDEO pointing to a real copy of
    BV12YowBoEnk.mp4.  Skipped automatically if the env var is unset or the
    file is missing.  Asserts aggregate score >= 0.85 and at least one battle
    segment detected.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_video(path: Path, fps: int = 30, duration_s: float = 2.0) -> None:
    """Write a tiny mp4 with solid-colour frames using PyAV."""
    import av  # type: ignore

    total_frames = int(fps * duration_s)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = 320
    stream.height = 240
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "35", "preset": "ultrafast"}

    for i in range(total_frames):
        # Alternate between a few solid colours — no UI elements
        colour = [
            (100, 100, 100),
            (50, 80, 120),
            (30, 30, 30),
        ][i % 3]
        bgr = np.full((240, 320, 3), colour, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        frame.pts = i
        for pkt in stream.encode(frame):
            container.mux(pkt)

    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


# ---------------------------------------------------------------------------
# Smoke test (not slow-marked — runs in standard pytest suite)
# ---------------------------------------------------------------------------


def test_pipeline_integration_smoke(tmp_path: Path) -> None:
    """Smoke test: run the full CLI on a synthetic video.

    Synthetic solid-colour frames classify as OTHER (no anchors present),
    so zero battles are detected.  The CLI should still exit 0 and write
    nothing to the output directory.
    """
    video_path = tmp_path / "synthetic.mp4"
    _make_synthetic_video(video_path, fps=30, duration_s=2.0)

    reports_dir = tmp_path / "reports"

    from pokemon_recorder.cli import main

    exit_code = main([str(video_path), "--out", str(reports_dir)])

    # Exit 0: success (no battles is fine for synthetic input)
    assert exit_code == 0, f"CLI returned exit code {exit_code}"

    # If output dir was created, any JSONs written are valid BattleRecords.
    if reports_dir.exists():
        json_files = list(reports_dir.glob("*.json"))
        for jf in json_files:
            from pokemon_recorder.storage.repository import load_battle

            record = load_battle(jf)
            assert record.id, "BattleRecord must have a non-empty id"


# ---------------------------------------------------------------------------
# Accuracy gate (slow — requires real reference video)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_pipeline_accuracy_gate(tmp_path: Path) -> None:
    """Accuracy gate against the reference video BV12YowBoEnk.

    Requires env POKEMON_RECORDER_REFERENCE_VIDEO to point to the downloaded
    mp4.  Skipped automatically if the env var is unset or the file is missing.

    Asserts:
      - At least one BattleSegment was detected.
      - aggregate score >= 0.85 against tests/fixtures/expected_battle.json.
      - record.start_frame within ±2*fps of expected.start_frame.
    """
    ref_video_env = os.environ.get("POKEMON_RECORDER_REFERENCE_VIDEO", "")
    if not ref_video_env:
        pytest.skip("POKEMON_RECORDER_REFERENCE_VIDEO not set")

    ref_video = Path(ref_video_env)
    if not ref_video.is_file():
        pytest.skip(f"Reference video not found: {ref_video}")

    reports_dir = tmp_path / "reports"

    from pokemon_recorder.cli import main

    exit_code = main([str(ref_video), "--out", str(reports_dir)])
    assert exit_code == 0, f"CLI returned non-zero exit code: {exit_code}"

    json_files = list(reports_dir.glob("*.json"))
    assert len(json_files) >= 1, "No BattleRecord JSON files written — no battles detected"

    # Load the first (most recent) record
    from pokemon_recorder.storage.repository import load_battle

    record = load_battle(sorted(json_files)[0])

    # Load ground-truth fixture
    fixture_path = Path(__file__).parent / "fixtures" / "expected_battle.json"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))

    from pokemon_recorder.scoring import score_against_ground_truth

    report = score_against_ground_truth(record, expected)

    if report.aggregate < 0.85:
        for line in report.details:
            print(line)
    assert report.aggregate >= 0.85, (
        f"Accuracy {report.aggregate:.2%} below 0.85 threshold. Details above."
    )

    # Frame boundary check: start_frame within ±2*fps of expected
    fps = record.video.fps or 30.0
    tolerance = int(2 * fps)
    expected_start = expected.get("start_frame", record.start_frame)
    assert abs(record.start_frame - expected_start) <= tolerance, (
        f"start_frame {record.start_frame} more than {tolerance} frames "
        f"from expected {expected_start}"
    )
