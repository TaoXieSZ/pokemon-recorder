"""Tests for pipeline.ocr — Step 8."""

from __future__ import annotations

import numpy as np
import pytest


def _fake_rapid_ocr_result():
    """Return a scripted RapidOCR result tuple."""
    bbox = [[10, 5], [90, 5], [90, 25], [10, 25]]
    return ([[bbox, "Flamethrower", 0.92]], 0.01)


def test_recognize_converts_to_ocr_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """OcrEngine.recognize must convert RapidOCR tuples to OcrToken."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    # Reset singleton so monkeypatch of _load_model is clean
    ocr_mod._engine_singleton = None

    engine = ocr_mod.OcrEngine()

    class _FakeModel:
        def __call__(self, crop):
            return _fake_rapid_ocr_result()

    monkeypatch.setattr(engine, "_model", _FakeModel())
    # Override _load_model so it doesn't re-instantiate RapidOCR
    monkeypatch.setattr(engine, "_load_model", lambda: _FakeModel())

    crop = np.zeros((80, 600, 3), dtype=np.uint8)
    tokens = engine.recognize(crop)

    assert len(tokens) == 1
    tok = tokens[0]
    assert tok.text == "Flamethrower"
    assert abs(tok.confidence - 0.92) < 1e-6
    # bbox should be (x, y, w, h)
    assert len(tok.bbox) == 4
    assert tok.bbox[2] > 0  # width > 0
    assert tok.bbox[3] > 0  # height > 0


def test_singleton_same_instance() -> None:
    """Two OcrEngine() calls must return the same object."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None  # reset
    a = ocr_mod.OcrEngine()
    b = ocr_mod.OcrEngine()
    assert a is b


def test_crop_hp_bar_shape() -> None:
    """crop_hp_bar with explicit whole-frame viewport returns a non-empty crop."""
    from pokemon_recorder.pipeline.ocr import crop_hp_bar

    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Whole-frame viewport for legacy behaviour
    crop = crop_hp_bar(frame, "player1", viewport=(0, 0, w, h))
    assert crop.ndim == 3
    assert crop.shape[2] == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_crop_hp_bar_player2_shape() -> None:
    from pokemon_recorder.pipeline.ocr import crop_hp_bar

    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_hp_bar(frame, "player2", viewport=(0, 0, w, h))
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_crop_damage_overlay_shape() -> None:
    from pokemon_recorder.pipeline.ocr import crop_damage_overlay

    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_damage_overlay(frame, viewport=(0, 0, w, h))
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_crop_result_banner_shape() -> None:
    from pokemon_recorder.pipeline.ocr import crop_result_banner

    h, w = 1080, 1920
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_result_banner(frame, viewport=(0, 0, w, h))
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_crop_hp_bar_without_viewport_infers_sane_crop() -> None:
    """crop_hp_bar without explicit viewport infers one and returns non-empty crop."""
    from pokemon_recorder.pipeline.ocr import crop_hp_bar

    frame = np.zeros((480, 852, 3), dtype=np.uint8)
    crop = crop_hp_bar(frame, "player1")
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    # Must be within frame bounds
    assert crop.shape[0] <= 480
    assert crop.shape[1] <= 852


def test_crop_result_banner_without_viewport_infers_sane_crop() -> None:
    """crop_result_banner without explicit viewport infers one and returns non-empty crop."""
    from pokemon_recorder.pipeline.ocr import crop_result_banner

    frame = np.zeros((480, 852, 3), dtype=np.uint8)
    crop = crop_result_banner(frame)
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


# ---------------------------------------------------------------------------
# v0.3 anchor-driven crop helpers
# ---------------------------------------------------------------------------


def test_crop_turn_banner_within_frame_bounds() -> None:
    """crop_turn_banner returns a sub-array within frame bounds when anchor present."""
    from pokemon_recorder.pipeline import anchor_layout as al
    from pokemon_recorder.pipeline.ocr import crop_turn_banner

    al.clear_cache()
    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_turn_banner(frame)
    assert crop.ndim == 3
    assert crop.shape[2] == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert crop.shape[0] <= h
    assert crop.shape[1] <= w


def test_crop_combined_hp_player1_shape() -> None:
    """crop_combined_hp(frame, 'player1') returns the bottom-left region per anchors.toml."""
    from pokemon_recorder.pipeline import anchor_layout as al
    from pokemon_recorder.pipeline.ocr import crop_combined_hp

    al.clear_cache()
    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_combined_hp(frame, "player1")
    assert crop.ndim == 3
    assert crop.shape[2] == 3
    # anchor hp_bar_player1: bbox=(10, 348, 311, 80) -> shape ~(80, 311, 3)
    assert crop.shape[0] > 0 and crop.shape[1] > 0
    assert crop.shape[0] <= h
    assert crop.shape[1] <= w


def test_crop_hp_row_active_is_top_half() -> None:
    """crop_hp_row(frame, 'player1', 'active') returns the top half of combined region."""
    from pokemon_recorder.pipeline import anchor_layout as al
    from pokemon_recorder.pipeline.ocr import crop_combined_hp, crop_hp_row

    al.clear_cache()
    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    combined = crop_combined_hp(frame, "player1")
    active = crop_hp_row(frame, "player1", "active")
    assert active.ndim == 3
    assert active.shape[0] > 0
    # active should be roughly half the height of combined
    assert active.shape[0] <= combined.shape[0]
    assert active.shape[1] == combined.shape[1]


def test_crop_hp_row_ally_is_bottom_half() -> None:
    """crop_hp_row(frame, 'player1', 'ally') returns the bottom half of combined region."""
    from pokemon_recorder.pipeline import anchor_layout as al
    from pokemon_recorder.pipeline.ocr import crop_combined_hp, crop_hp_row

    al.clear_cache()
    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    combined = crop_combined_hp(frame, "player1")
    ally = crop_hp_row(frame, "player1", "ally")
    assert ally.ndim == 3
    assert ally.shape[0] > 0
    assert ally.shape[0] <= combined.shape[0]
    assert ally.shape[1] == combined.shape[1]


def test_crop_helpers_fallback_when_anchors_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """When anchor_layout returns {}, helpers fall back to viewport-fractional and return non-empty crops."""
    from pokemon_recorder.pipeline import anchor_layout as al

    al.clear_cache()
    monkeypatch.setattr(al, "load_anchor_bboxes", lambda *a, **kw: {})

    from pokemon_recorder.pipeline.ocr import (
        crop_combined_hp,
        crop_damage_overlay,
        crop_move_box,
        crop_turn_banner,
    )

    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)

    for fn, args in [
        (crop_turn_banner, (frame,)),
        (crop_combined_hp, (frame, "player1")),
        (crop_move_box, (frame,)),
        (crop_damage_overlay, (frame,)),
    ]:
        crop = fn(*args)
        assert crop.ndim == 3, f"{fn.__name__} returned wrong ndim"
        assert crop.shape[0] > 0 and crop.shape[1] > 0, f"{fn.__name__} returned empty crop"

    # restore cache
    al.clear_cache()


def test_crop_pokemon_nameplate_legacy_alias() -> None:
    """crop_pokemon_nameplate still works via legacy alias."""
    from pokemon_recorder.pipeline.ocr import crop_pokemon_nameplate

    h, w = 480, 852
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    crop = crop_pokemon_nameplate(frame, "player1", viewport=(0, 0, w, h))
    assert crop.ndim == 3
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_recognize_batch() -> None:
    """recognize_batch returns one list per crop."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    engine = ocr_mod.OcrEngine()

    class _FakeModel:
        def __call__(self, crop):
            return _fake_rapid_ocr_result()

    monkeypatch_model = _FakeModel()
    engine._model = monkeypatch_model

    crops = [np.zeros((80, 600, 3), dtype=np.uint8) for _ in range(3)]
    results = engine.recognize_batch(crops)
    assert len(results) == 3
    for res in results:
        assert isinstance(res, list)
