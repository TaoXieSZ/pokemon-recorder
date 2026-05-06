"""Tests for the FastAPI web dashboard.

Includes a path-traversal regression test (H1) that verifies the
/api/video/{battle_id} endpoint refuses to serve files outside the allowlist.

Design note: the server module is imported once at module level so the FastAPI
app singleton is shared across all tests.  Per-test isolation is achieved by
patching os.environ before each request (the server reads env at call time via
_reports_dir() and _video_root_allowlist()).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Import the app at module level so the singleton is stable across tests.
from pokemon_recorder.web.server import app

_CLIENT = TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_battle_record(reports_dir: Path, video_path: str) -> str:
    """Write a minimal BattleRecord JSON and return the battle id."""
    from pokemon_recorder.domain.models import BattleRecord, VideoSource

    record = BattleRecord(
        id="test-battle-00000100",
        video=VideoSource(
            path=video_path,
            fps=30.0,
            resolution=(1920, 1080),
            duration_seconds=60.0,
        ),
        start_frame=100,
        end_frame=400,
        generated_at=datetime(2024, 1, 1, 0, 0, 0),
    )
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"{record.id}.json"
    json_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return record.id


# ---------------------------------------------------------------------------
# Path-traversal regression (H1)
# ---------------------------------------------------------------------------


def test_video_endpoint_blocks_path_outside_allowlist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GET /api/video/{id} must return 403 when the video path is outside the allowlist.

    We write a BattleRecord whose video.path points to a file in tmp_path and
    set POKEMON_RECORDER_VIDEO_ROOTS to an empty string so the allowlist is
    empty.  Expect 403.
    """
    reports_dir = tmp_path / "reports"
    outside_video = tmp_path / "outside" / "secret.mp4"
    outside_video.parent.mkdir(parents=True, exist_ok=True)
    outside_video.write_bytes(b"fake mp4 data")

    battle_id = _write_battle_record(reports_dir, str(outside_video))

    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("POKEMON_RECORDER_VIDEO_ROOTS", "")  # empty allowlist
    response = _CLIENT.get(f"/api/video/{battle_id}")
    assert response.status_code == 403, (
        f"Expected 403 for out-of-allowlist path, got {response.status_code}: {response.text}"
    )


def test_video_endpoint_serves_allowed_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """GET /api/video/{id} must return 200 when the video is inside the allowlist.

    We create a real video file inside a tmp_path subdir, add that subdir to
    POKEMON_RECORDER_VIDEO_ROOTS, and expect a 200 response.
    """
    reports_dir = tmp_path / "reports"
    video_root = tmp_path / "video_root"
    video_root.mkdir()
    video_file = video_root / "test_video.mp4"
    video_file.write_bytes(b"fake mp4 bytes")

    battle_id = _write_battle_record(reports_dir, str(video_file))

    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(reports_dir))
    monkeypatch.setenv("POKEMON_RECORDER_VIDEO_ROOTS", str(video_root))
    response = _CLIENT.get(f"/api/video/{battle_id}")
    # 200 (full) or 206 (partial) are both acceptable
    assert response.status_code in (200, 206), (
        f"Expected 200/206 for allowed path, got {response.status_code}: {response.text}"
    )


# ---------------------------------------------------------------------------
# Basic API smoke tests
# ---------------------------------------------------------------------------


def test_list_battles_empty(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/battles returns [] when no records exist."""
    reports_dir = tmp_path / "empty_reports"
    reports_dir.mkdir()

    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(reports_dir))
    response = _CLIENT.get("/api/battles")
    assert response.status_code == 200
    assert response.json() == []


def test_get_battle_not_found(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/battles/{id} returns 404 for unknown id."""
    reports_dir = tmp_path / "empty_reports2"
    reports_dir.mkdir()

    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(reports_dir))
    response = _CLIENT.get("/api/battles/nonexistent-00000001")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# battle_id input validation (S2)
# ---------------------------------------------------------------------------


def test_get_battle_invalid_id_space(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/battles/{id} returns 400 for battle_id with spaces."""
    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(tmp_path))
    response = _CLIENT.get("/api/battles/foo bar")
    assert response.status_code == 400


def test_get_battle_invalid_id_no_suffix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/battles/{id} returns 400 for battle_id that lacks the numeric suffix."""
    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(tmp_path))
    response = _CLIENT.get("/api/battles/noid")
    assert response.status_code == 400


def test_video_invalid_id_no_suffix(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/video/{id} returns 400 for battle_id that lacks the numeric suffix."""
    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(tmp_path))
    response = _CLIENT.get("/api/video/noid")
    assert response.status_code == 400


def test_get_battle_path_traversal_blocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/battles/../etc/hosts must not return 200 (FastAPI normalises the path)."""
    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(tmp_path))
    response = _CLIENT.get("/api/battles/../etc/hosts")
    # FastAPI router normalises away '..' segments before reaching our handler;
    # the request resolves to a different route and returns 4xx.
    assert response.status_code >= 400


def test_video_path_traversal_blocked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """GET /api/video/../etc/hosts must not return 200."""
    monkeypatch.setenv("POKEMON_RECORDER_REPORTS_DIR", str(tmp_path))
    response = _CLIENT.get("/api/video/../etc/hosts")
    assert response.status_code >= 400
