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


def _run_cli_and_capture_dense_fps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra_args: list[str] | None = None
) -> list[float]:
    """Run the CLI through a fake pipeline and return dense OCR rates seen."""
    from pokemon_recorder.domain.models import VideoSource
    from pokemon_recorder.pipeline.battle_detector import BattleSegment

    video_path = tmp_path / "synthetic.mp4"
    video_path.write_bytes(b"placeholder")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    seen_dense_fps: list[float] = []

    import pokemon_recorder.pipeline.battle_detector as detector_mod
    import pokemon_recorder.pipeline.frame_classifier as classifier_mod
    import pokemon_recorder.pipeline.ingest as ingest_mod
    import pokemon_recorder.pipeline.turn_extractor as turn_mod
    import pokemon_recorder.storage.repository as repository_mod

    monkeypatch.setattr(
        ingest_mod,
        "probe",
        lambda path: VideoSource(
            path=str(video_path),
            fps=30.0,
            resolution=(320, 240),
            duration_seconds=1.0,
        ),
    )
    monkeypatch.setattr(
        ingest_mod,
        "iter_frames",
        lambda path, target_fps: iter([(0, 0.0, frame)]),
    )
    monkeypatch.setattr(
        ingest_mod,
        "iter_window",
        lambda path, start_ts, end_ts, target_fps=None: iter([(0, 0.0, frame)]),
    )
    monkeypatch.setattr(classifier_mod, "classify", lambda bgr: ("BATTLE_TURN", 0.99))
    monkeypatch.setattr(
        detector_mod,
        "detect",
        lambda classifications: [BattleSegment(start_frame=0, end_frame=0)],
    )
    monkeypatch.setattr(turn_mod, "extract_team_rosters", lambda *args, **kwargs: [])

    def _extract_turns(*args, dense_ocr_fps=4.0, **kwargs):
        seen_dense_fps.append(dense_ocr_fps)
        return []

    monkeypatch.setattr(turn_mod, "extract_turns", _extract_turns)
    monkeypatch.setattr(
        repository_mod,
        "save_battle",
        lambda record, out_dir: (tmp_path / "battle.json", tmp_path / "battle.md"),
    )

    from pokemon_recorder.cli import main

    exit_code = main([
        str(video_path),
        "--out",
        str(tmp_path / "reports"),
        *(extra_args or []),
    ])

    assert exit_code == 0
    return seen_dense_fps


def test_cli_passes_ocr_dense_fps_to_turn_extractor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CLI threads --ocr-dense-fps into turn extraction."""
    seen_dense_fps = _run_cli_and_capture_dense_fps(
        monkeypatch, tmp_path, ["--ocr-dense-fps", "2"]
    )

    assert seen_dense_fps == [2.0]


def test_cli_passes_default_ocr_dense_fps_to_turn_extractor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """CLI default dense OCR rate stays aligned with extractor default."""
    seen_dense_fps = _run_cli_and_capture_dense_fps(monkeypatch, tmp_path)

    assert seen_dense_fps == [4.0]


def test_cli_rejects_non_positive_ocr_dense_fps(tmp_path: Path) -> None:
    """Invalid dense OCR rates fail during CLI argument validation."""
    from pokemon_recorder.cli import main

    exit_code = main([str(tmp_path / "missing.mp4"), "--ocr-dense-fps", "0"])

    assert exit_code == 1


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
