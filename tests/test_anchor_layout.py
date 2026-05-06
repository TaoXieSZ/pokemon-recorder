"""Tests for pipeline.anchor_layout — Step 1."""

from __future__ import annotations

from pathlib import Path



def _reset_cache():
    from pokemon_recorder.pipeline.anchor_layout import clear_cache
    clear_cache()


# ---------------------------------------------------------------------------
# Load real anchors.toml
# ---------------------------------------------------------------------------


def test_load_real_anchors_has_expected_keys() -> None:
    """Loading the repo anchors.toml must yield all 7 expected labels."""
    _reset_cache()
    from pokemon_recorder.pipeline.anchor_layout import load_anchor_bboxes

    bboxes = load_anchor_bboxes()
    expected = {
        "turn_banner",
        "hp_bar_player1",
        "hp_bar_player2",
        "move_panel_edge",
        "team_preview_lineup",
        "result_win",
        "result_lose",
    }
    assert expected <= set(bboxes.keys()), f"Missing keys: {expected - set(bboxes.keys())}"


def test_bbox_values_are_4_ints() -> None:
    """Each bbox must be a 4-tuple of ints."""
    _reset_cache()
    from pokemon_recorder.pipeline.anchor_layout import load_anchor_bboxes

    bboxes = load_anchor_bboxes()
    for label, bbox in bboxes.items():
        assert len(bbox) == 4, f"{label}: expected 4-tuple, got {bbox}"
        for v in bbox:
            assert isinstance(v, int), f"{label}: non-int value {v!r}"


# ---------------------------------------------------------------------------
# Last-wins semantics
# ---------------------------------------------------------------------------


def test_last_entry_wins(tmp_path: Path) -> None:
    """If turn_banner appears twice, the second entry's bbox must win."""
    toml_content = """\
[[anchors]]
label = "turn_banner"
frame_index = 100
bbox = [10, 20, 100, 50]

[[anchors]]
label = "turn_banner"
frame_index = 200
bbox = [84, 305, 553, 81]
"""
    toml_file = tmp_path / "anchors.toml"
    toml_file.write_text(toml_content)

    from pokemon_recorder.pipeline.anchor_layout import load_anchor_bboxes
    bboxes = load_anchor_bboxes(toml_path=toml_file)
    assert bboxes["turn_banner"] == (84, 305, 553, 81), (
        f"Expected last entry to win, got {bboxes['turn_banner']}"
    )


# ---------------------------------------------------------------------------
# Missing toml returns empty dict
# ---------------------------------------------------------------------------


def test_missing_toml_returns_empty(tmp_path: Path) -> None:
    """A missing toml path must return {} without raising."""
    from pokemon_recorder.pipeline.anchor_layout import load_anchor_bboxes
    result = load_anchor_bboxes(toml_path=tmp_path / "nonexistent.toml")
    assert result == {}


# ---------------------------------------------------------------------------
# Placeholder example entry is skipped
# ---------------------------------------------------------------------------


def test_placeholder_entry_is_skipped(tmp_path: Path) -> None:
    """Entry with bbox=[0,800,1920,200] must be skipped."""
    toml_content = """\
[[anchors]]
label = "turn_banner"
frame_index = 100
bbox = [0, 800, 1920, 200]

[[anchors]]
label = "hp_bar_player1"
frame_index = 6300
bbox = [10, 348, 311, 80]
"""
    toml_file = tmp_path / "anchors.toml"
    toml_file.write_text(toml_content)

    from pokemon_recorder.pipeline.anchor_layout import load_anchor_bboxes
    bboxes = load_anchor_bboxes(toml_path=toml_file)
    # turn_banner placeholder must be absent
    assert "turn_banner" not in bboxes, "Placeholder entry should have been skipped"
    # real entry must be present
    assert "hp_bar_player1" in bboxes


# ---------------------------------------------------------------------------
# get_anchor convenience wrapper
# ---------------------------------------------------------------------------


def test_get_anchor_returns_bbox() -> None:
    _reset_cache()
    from pokemon_recorder.pipeline.anchor_layout import get_anchor

    bbox = get_anchor("turn_banner")
    assert bbox is not None
    assert len(bbox) == 4


def test_get_anchor_missing_returns_none() -> None:
    _reset_cache()
    from pokemon_recorder.pipeline.anchor_layout import get_anchor

    assert get_anchor("nonexistent_label_xyz") is None
