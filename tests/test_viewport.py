"""Tests for pipeline.viewport — find_game_viewport heuristic."""

from __future__ import annotations

import numpy as np
import pytest

from pokemon_recorder.pipeline.viewport import find_game_viewport


def _blank(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_heuristic_852x480_sane_defaults() -> None:
    """Heuristic for 852×480 frame returns sensible game viewport."""
    frame = _blank(480, 852)
    x, y, w, h = find_game_viewport(frame)
    # Must be within frame bounds
    assert x >= 0
    assert y >= 0
    assert w > 0
    assert h > 0
    assert x + w <= 852
    assert y + h <= 480
    # Bilibili heuristic: left ~74% of width, minus header/footer strips
    assert w == int(852 * 0.74)  # 630
    assert y == 30
    assert h == 480 - 30 - 50  # 400


def test_heuristic_1920x1080_proportionally_similar() -> None:
    """Heuristic for 1920×1080 frame returns proportionally similar viewport fractions."""
    frame = _blank(1080, 1920)
    x, y, w, h = find_game_viewport(frame)
    assert x >= 0
    assert y >= 0
    assert w > 0
    assert h > 0
    assert x + w <= 1920
    assert y + h <= 1080
    # Width fraction should be ~74% of 1920
    assert w == int(1920 * 0.74)
    assert y == 30
    assert h == 1080 - 30 - 50


def test_explicit_override_returned_exactly() -> None:
    """override=(10, 20, 100, 200) is returned as-is (within frame bounds)."""
    frame = _blank(480, 852)
    result = find_game_viewport(frame, override=(10, 20, 100, 200))
    assert result == (10, 20, 100, 200)


def test_env_override_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    """POKEMON_RECORDER_VIEWPORT env var is parsed and returned."""
    monkeypatch.setenv("POKEMON_RECORDER_VIEWPORT", "0,0,500,400")
    frame = _blank(480, 852)
    result = find_game_viewport(frame)
    assert result == (0, 0, 500, 400)


def test_out_of_bounds_override_clipped() -> None:
    """An override that exceeds frame dimensions is clipped to frame bounds."""
    frame = _blank(480, 852)
    # Provide a viewport much larger than the frame
    x, y, w, h = find_game_viewport(frame, override=(0, 0, 9999, 9999))
    assert x + w <= 852
    assert y + h <= 480
    assert w > 0
    assert h > 0


def test_env_override_does_not_apply_when_override_arg_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The override arg takes precedence over the env var."""
    monkeypatch.setenv("POKEMON_RECORDER_VIEWPORT", "0,0,500,400")
    frame = _blank(480, 852)
    result = find_game_viewport(frame, override=(10, 20, 100, 200))
    assert result == (10, 20, 100, 200)
