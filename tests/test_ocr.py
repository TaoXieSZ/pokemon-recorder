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


def test_recognize_batch_validates_kinds_length() -> None:
    """recognize_batch rejects kind lists that don't align with crop count."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    engine = ocr_mod.OcrEngine()

    crops = [np.zeros((80, 600, 3), dtype=np.uint8)]
    with pytest.raises(ValueError, match="kinds length"):
        engine.recognize_batch(crops, kinds=["pokemon_name", "move_panel"])


def test_coreml_backend_routes_only_eligible_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """coreml-rec defaults to the benchmark-approved pokemon_name crop kind."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    monkeypatch.setenv("POKEMON_RECORDER_OCR_BACKEND", "coreml-rec")
    engine = ocr_mod.OcrEngine()
    crop = np.zeros((12, 34, 3), dtype=np.uint8)
    cpu_token = ocr_mod.OcrToken("cpu", 0.8, (1, 2, 3, 4))
    coreml_token = ocr_mod.OcrToken("coreml", 0.9, (0, 0, 34, 12))

    calls: list[str] = []

    class _FakeCoreMl:
        def recognize(self, crop):
            calls.append("coreml")
            return [coreml_token]

    monkeypatch.setattr(engine, "_coreml_backend", _FakeCoreMl())
    monkeypatch.setattr(engine, "_recognize_cpu", lambda crop: [cpu_token])

    assert engine.recognize(crop, kind="pokemon_name") == [coreml_token]
    assert engine.recognize(crop, kind="turn_banner") == [cpu_token]
    assert engine.recognize(crop, kind="move_panel") == [cpu_token]
    assert engine.recognize(crop, kind="result_banner") == [cpu_token]
    assert engine.recognize(crop, kind="generic") == [cpu_token]
    assert calls == ["coreml"]


def test_coreml_backend_can_enable_all_eligible_kinds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit env configuration can route all eligible crop kinds to CoreML."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    monkeypatch.setenv("POKEMON_RECORDER_OCR_BACKEND", "coreml-rec")
    monkeypatch.setenv("POKEMON_RECORDER_OCR_COREML_KINDS", "all")
    engine = ocr_mod.OcrEngine()
    crop = np.zeros((12, 34, 3), dtype=np.uint8)
    cpu_token = ocr_mod.OcrToken("cpu", 0.8, (1, 2, 3, 4))
    coreml_token = ocr_mod.OcrToken("coreml", 0.9, (0, 0, 34, 12))

    calls: list[str] = []

    class _FakeCoreMl:
        def recognize(self, crop):
            calls.append("coreml")
            return [coreml_token]

    monkeypatch.setattr(engine, "_coreml_backend", _FakeCoreMl())
    monkeypatch.setattr(engine, "_recognize_cpu", lambda crop: [cpu_token])

    assert engine.recognize(crop, kind="pokemon_name") == [coreml_token]
    assert engine.recognize(crop, kind="turn_banner") == [coreml_token]
    assert engine.recognize(crop, kind="move_panel") == [coreml_token]
    assert engine.recognize(crop, kind="result_banner") == [cpu_token]
    assert engine.recognize(crop, kind="generic") == [cpu_token]
    assert calls == ["coreml", "coreml", "coreml"]


def test_coreml_backend_fallback_is_cpu_and_observable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CoreML unavailability falls back to CPU and records the reason."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    monkeypatch.setenv("POKEMON_RECORDER_OCR_BACKEND", "coreml-rec")
    engine = ocr_mod.OcrEngine()
    crop = np.zeros((12, 34, 3), dtype=np.uint8)
    cpu_token = ocr_mod.OcrToken("cpu", 0.8, (1, 2, 3, 4))

    class _FakeCoreMl:
        def recognize(self, crop):
            raise ocr_mod.OcrBackendUnavailable("fixture missing")

    monkeypatch.setattr(engine, "_coreml_backend", _FakeCoreMl())
    monkeypatch.setattr(engine, "_recognize_cpu", lambda crop: [cpu_token])

    assert engine.recognize(crop, kind="pokemon_name") == [cpu_token]
    assert engine._coreml_fallback_reasons["fixture missing"] == 1


def test_coreml_backend_strict_mode_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict CoreML mode surfaces backend failures instead of substituting CPU."""
    import pokemon_recorder.pipeline.ocr as ocr_mod

    ocr_mod._engine_singleton = None
    monkeypatch.setenv("POKEMON_RECORDER_OCR_BACKEND", "coreml-rec")
    monkeypatch.setenv("POKEMON_RECORDER_OCR_COREML_STRICT", "1")
    engine = ocr_mod.OcrEngine()
    crop = np.zeros((12, 34, 3), dtype=np.uint8)

    class _FakeCoreMl:
        def recognize(self, crop):
            raise ocr_mod.OcrBackendUnavailable("fixture missing")

    monkeypatch.setattr(engine, "_coreml_backend", _FakeCoreMl())
    monkeypatch.setattr(engine, "_recognize_cpu", lambda crop: pytest.fail("CPU fallback used"))

    with pytest.raises(ocr_mod.OcrBackendUnavailable, match="fixture missing"):
        engine.recognize(crop, kind="pokemon_name")


def test_coreml_provider_config_strict_mode_excludes_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strict provider config requests CoreML without an explicit CPU provider."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend

    monkeypatch.setenv("POKEMON_RECORDER_OCR_COREML_STRICT", "1")
    config = CoreMlRecBackend.provider_config()

    assert config["strict"] is True
    assert config["disable_cpu_ep_fallback"] is True
    assert config["providers"] == [
        ("CoreMLExecutionProvider", CoreMlRecBackend.provider_options)
    ]


def test_preprocess_rec_crop_fixed_shape() -> None:
    """CoreML rec preprocessing emits [1, 3, 48, 320]."""
    from pokemon_recorder.pipeline.ocr import _preprocess_rec_crop

    crop = np.zeros((24, 80, 3), dtype=np.uint8)
    tensor = _preprocess_rec_crop(crop)
    assert tensor.shape == (1, 3, 48, 320)
    assert tensor.dtype == np.float32


def test_decode_ctc_output_collapses_blanks_and_repeats() -> None:
    """CTC decode collapses repeated labels and removes blank index 0."""
    from pokemon_recorder.pipeline.ocr import _decode_ctc_output

    characters = ["blank", "皮", "卡", "丘"]
    preds = np.zeros((1, 6, len(characters)), dtype=np.float32)
    sequence = [1, 1, 0, 2, 2, 3]
    for pos, idx in enumerate(sequence):
        preds[0, pos, idx] = 0.9

    text, confidence = _decode_ctc_output(preds, characters)
    assert text == "皮卡丘"
    assert confidence == pytest.approx(0.9)


def test_coreml_backend_returns_whole_crop_bbox() -> None:
    """Recognition-only CoreML tokens use the whole crop as bbox."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend

    class _Input:
        name = "x"
        shape = [1, 3, 48, 320]

    class _Session:
        def get_inputs(self):
            return [_Input()]

        def run(self, output_names, feed):
            preds = np.zeros((1, 2, 3), dtype=np.float32)
            preds[0, 0, 1] = 0.9
            preds[0, 1, 2] = 0.8
            return [preds]

    backend = CoreMlRecBackend(
        session=_Session(),
        input_name="x",
        characters=["blank", "A", "B"],
    )
    crop = np.zeros((11, 22, 3), dtype=np.uint8)
    tokens = backend.recognize(crop)
    assert tokens == [("AB", pytest.approx(0.85), (0, 0, 22, 11))]


def test_coreml_backend_rejects_incompatible_input_shape() -> None:
    """Backend load rejects clear input-shape mismatches."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend, OcrBackendUnavailable

    class _Input:
        name = "x"
        shape = [1, 3, 32, 320]

    class _Session:
        def get_inputs(self):
            return [_Input()]

    with pytest.raises(OcrBackendUnavailable, match="incompatible"):
        CoreMlRecBackend(
            session=_Session(),
            input_name="x",
            characters=["blank", "A"],
        )


@pytest.mark.parametrize(
    "shape",
    [
        [2, 3, 48, 320],
        [1, 3, 48, 640],
    ],
)
def test_coreml_backend_rejects_concrete_batch_or_width_mismatch(
    shape: list[int],
) -> None:
    """Backend load rejects concrete batch/width mismatches."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend, OcrBackendUnavailable

    class _Input:
        name = "x"

    _Input.shape = shape

    class _Session:
        def get_inputs(self):
            return [_Input()]

    with pytest.raises(OcrBackendUnavailable, match="incompatible"):
        CoreMlRecBackend(
            session=_Session(),
            input_name="x",
            characters=["blank", "A"],
        )


def test_coreml_backend_allows_dynamic_batch_and_width() -> None:
    """Backend load allows symbolic batch/width while fixed runtime input is used."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend

    class _Input:
        name = "x"
        shape = ["DynamicDimension.0", 3, 48, "DynamicDimension.1"]

    class _Session:
        def get_inputs(self):
            return [_Input()]

    backend = CoreMlRecBackend(
        session=_Session(),
        input_name="x",
        characters=["blank", "A"],
    )
    assert backend.input_name == "x"


def test_coreml_backend_rejects_dynamic_channel_or_height() -> None:
    """Backend load rejects symbolic or unknown channel/height dimensions."""
    from pokemon_recorder.pipeline.ocr import CoreMlRecBackend, OcrBackendUnavailable

    class _Input:
        name = "x"
        shape = [1, 3, "DynamicDimension.0", 320]

    class _Session:
        def get_inputs(self):
            return [_Input()]

    with pytest.raises(OcrBackendUnavailable, match="incompatible"):
        CoreMlRecBackend(
            session=_Session(),
            input_name="x",
            characters=["blank", "A"],
        )
