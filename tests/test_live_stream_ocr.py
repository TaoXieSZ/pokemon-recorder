"""StreamingTurnExtractor unit tests — flush + state machine.

These tests mock both ``classify`` and ``_extract_turn_from_dense_frames``
so they cover only the streaming wrapper logic: sub-sampling, BATTLE_TURN
gating, 2-second flush windows, and the BattleStarted / BattleEnded
state machine. The underlying OCR + turn extraction is covered by the
offline test suite.
"""

from __future__ import annotations

import numpy as np
import pytest


pytest.importorskip("PyQt6", reason="live module imports PyQt6")


@pytest.fixture
def streamer(monkeypatch: pytest.MonkeyPatch):
    """Build a StreamingTurnExtractor with deterministic stubs."""
    from pokemon_recorder.live import stream_ocr as mod

    # All frames look like BATTLE_TURN; let the test override per-call.
    calls = {"classify": [], "extract": [], "dense_frames": []}

    def fake_classify(bgr):
        cls = getattr(fake_classify, "next_cls", "BATTLE_TURN")
        calls["classify"].append(cls)
        return cls, 0.9

    monkeypatch.setattr(mod, "classify", fake_classify)

    # Synthetic Turn — only the fields the live overlay reads.
    class _StubTurn:
        def __init__(self, index: int):
            self.index = index

        def model_dump(self):
            return {
                "index": self.index,
                "actor_pokemon": "TestActor",
                "move": "TestMove",
                "target_pokemon": "TestTarget",
                "damage": 50,
                "crit_flag": False,
                "miss_flag": False,
                "faint_event": None,
                "weather_events": [],
                "terrain_events": [],
                "mega_events": [],
                "narrative_events": [],
                "frame_range": [0, 0],
            }

    def fake_extract(*, turn_index: int, dense_frames, **_kwargs):
        calls["extract"].append(turn_index)
        calls["dense_frames"].append([idx for idx, _ts, _bgr in dense_frames])
        return _StubTurn(turn_index)

    monkeypatch.setattr(mod, "_extract_turn_from_dense_frames", fake_extract)
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            return [[] for _ in crops]

    instance = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(instance, "_ensure_ocr", lambda: _StubOcrEngine())
    return instance, fake_classify, calls


def _bgr() -> np.ndarray:
    return np.zeros((64, 96, 3), dtype=np.uint8)


def test_first_battle_turn_triggers_battle_started(streamer) -> None:
    s, _, _ = streamer
    received: list[tuple[int, float]] = []
    s.battleStarted.connect(lambda idx, ts: received.append((idx, ts)))

    s.process_frame(0, 0.0, _bgr())
    assert received == [(0, 0.0)], "battleStarted should fire on first BATTLE_TURN"


def test_nonbattle_ocr_text_does_not_start_live_battle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            assert kinds == ["turn_banner", "generic"]
            return [
                [OcrToken("妖精之羽", 0.95, (0, 0, 10, 10))],
                [OcrToken("战斗音乐", 0.95, (0, 0, 10, 10))],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    started: list[tuple[int, float]] = []
    raw: list[dict] = []
    s.battleStarted.connect(lambda idx, ts: started.append((idx, ts)))
    s.rawTextReady.connect(raw.append)

    s.process_frame(0, 0.0, _bgr())

    assert started == []
    assert raw == []


def test_window_flush_emits_turn(streamer) -> None:
    s, _, _ = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    # 0.0s, 0.5s, 1.0s, 1.5s — still inside the 2 s window.
    for i, ts in enumerate([0.0, 0.5, 1.0, 1.5]):
        s.process_frame(i, ts, _bgr())
    assert payloads == [], "should not flush mid-window"

    # 2.0s crosses the window boundary.
    s.process_frame(4, 2.0, _bgr())
    assert len(payloads) == 1
    assert payloads[0]["actor_pokemon"] == "TestActor"
    assert payloads[0]["index"] == 0


def test_window_flush_suppresses_noise_turn_without_move_or_events(
    streamer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pokemon_recorder.live import stream_ocr as mod

    s, _, calls = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    class _NoiseTurn:
        def model_dump(self):
            return {
                "index": 0,
                "actor_pokemon": None,
                "move": None,
                "target_pokemon": None,
                "damage": 2,
                "crit_flag": False,
                "miss_flag": False,
                "faint_event": None,
                "weather_events": [],
                "terrain_events": [],
                "mega_events": [],
                "narrative_events": [],
                "frame_range": [0, 0],
            }

    monkeypatch.setattr(mod, "_extract_turn_from_dense_frames", lambda **_kwargs: _NoiseTurn())

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())
    s.process_frame(2, 1.0, _bgr())
    s.process_frame(3, 1.5, _bgr())
    s.process_frame(4, 2.0, _bgr())

    assert payloads == []
    assert calls["extract"] == []


def test_battle_result_run_triggers_battle_ended(streamer) -> None:
    s, fake_classify, _ = streamer
    started: list = []
    ended: list = []
    s.battleStarted.connect(lambda idx, ts: started.append((idx, ts)))
    s.battleEnded.connect(lambda idx, ts: ended.append((idx, ts)))

    # Start a battle, then 3 consecutive BATTLE_RESULT frames end it.
    s.process_frame(0, 0.0, _bgr())
    assert started

    fake_classify.next_cls = "BATTLE_RESULT"
    s.process_frame(1, 0.5, _bgr())
    s.process_frame(2, 1.0, _bgr())
    assert not ended, "battleEnded needs 3 consecutive BATTLE_RESULT frames"
    s.process_frame(3, 1.5, _bgr())
    assert ended == [(3, 1.5)]


def test_subsample_drops_high_rate_frames(streamer) -> None:
    s, _, calls = streamer
    # ocr_fps=2 → period 0.5s.  Five frames inside 0.25s should yield only
    # one classify() call.
    for i in range(5):
        s.process_frame(i, i * 0.05, _bgr())
    assert len(calls["classify"]) == 1


def test_action_select_frames_do_not_trigger_ocr(streamer) -> None:
    s, fake_classify, calls = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    fake_classify.next_cls = "ACTION_SELECT"
    for i, ts in enumerate([0.0, 0.5, 1.0, 1.5, 2.0]):
        s.process_frame(i, ts, _bgr())

    assert payloads == []
    assert calls["extract"] == []


def test_action_select_drops_tiny_prior_battle_window(streamer) -> None:
    s, fake_classify, calls = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())
    fake_classify.next_cls = "ACTION_SELECT"
    s.process_frame(1, 0.5, _bgr())

    assert payloads == []
    assert calls["extract"] == []
    assert calls["dense_frames"] == []


def test_action_select_flushes_prior_battle_frames_without_ocring_panel(streamer) -> None:
    s, fake_classify, calls = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())
    fake_classify.next_cls = "ACTION_SELECT"
    s.process_frame(2, 1.0, _bgr())

    assert len(payloads) == 1
    assert calls["extract"] == [0]
    assert calls["dense_frames"] == [[0, 1]]


def test_sustained_action_select_does_not_force_immediate_next_turn_flush(streamer) -> None:
    s, fake_classify, calls = streamer
    payloads: list[dict] = []
    s.turnReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())
    fake_classify.next_cls = "ACTION_SELECT"
    s.process_frame(2, 1.0, _bgr())
    s.process_frame(3, 5.0, _bgr())

    fake_classify.next_cls = "BATTLE_TURN"
    s.process_frame(4, 5.5, _bgr())

    assert len(payloads) == 1
    assert calls["extract"] == [0]
    assert calls["dense_frames"] == [[0, 1]]


def test_raw_text_ready_emits_deduped_ocr_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["generic", "generic", "generic", "generic"]:
                return [[], [], [], []]
            assert kinds == ["turn_banner", "generic"]
            return [
                [OcrToken("大嘴鸥使出了暴风！", 0.9, (0, 0, 10, 10))],
                [],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    s.rawTextReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())

    assert payloads == [
        {
            "frame_index": 0,
            "timestamp": 0.0,
            "texts": ["大嘴鸥使出了暴风！"],
        }
    ]


def test_raw_text_filters_timer_and_numeric_noise(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["generic", "generic", "generic", "generic"]:
                return [[], [], [], []]
            assert kinds == ["turn_banner", "generic"]
            return [
                [
                    OcrToken("06:18", 0.9, (0, 0, 10, 10)),
                    OcrToken("16", 0.9, (0, 0, 10, 10)),
                    OcrToken("三", 0.9, (0, 0, 10, 10)),
                    OcrToken("V", 0.9, (0, 0, 10, 10)),
                    OcrToken("@ 06:41", 0.9, (0, 0, 10, 10)),
                    OcrToken("?", 0.9, (0, 0, 10, 10)),
                    OcrToken("命中要害！", 0.9, (0, 0, 10, 10)),
                ],
                [],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    s.rawTextReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())

    assert payloads[0]["texts"] == ["命中要害！"]


def test_raw_text_scans_other_frames_after_battle_started(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    calls = {"count": 0}

    def fake_classify(_bgr):
        calls["count"] += 1
        return ("BATTLE_TURN", 0.9) if calls["count"] == 1 else ("OTHER", 0.2)

    monkeypatch.setattr(mod, "classify", fake_classify)
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["generic", "generic", "generic", "generic"]:
                return [[], [], [], []]
            assert kinds == ["turn_banner", "generic"]
            if calls["count"] == 1:
                return [[], []]
            return [
                [],
                [
                    OcrToken("大嘴鸥", 0.95, (0, 0, 10, 10)),
                    OcrToken("畏缩了，", 0.95, (0, 0, 10, 10)),
                    OcrToken("无法使出招式！", 0.95, (0, 0, 10, 10)),
                    OcrToken("畏缩了，无法使出招式！", 0.95, (0, 0, 10, 10)),
                ],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    s.rawTextReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())

    assert payloads == [
        {
            "frame_index": 1,
            "timestamp": 0.5,
            "texts": ["大嘴鸥", "畏缩了，无法使出招式！"],
        }
    ]


def test_semantic_event_ready_emits_from_raw_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["generic", "generic", "generic", "generic"]:
                return [[], [], [], []]
            assert kinds == ["turn_banner", "generic"]
            return [
                [
                    OcrToken("铝钢桥龙使出了", 0.95, (0, 0, 10, 10)),
                    OcrToken("电光束！", 0.95, (0, 0, 10, 10)),
                ],
                [],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    s.semanticEventReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())

    assert payloads
    assert payloads[0]["kind"] == "move_used"
    assert payloads[0]["actor"] == "铝钢桥龙"
    assert payloads[0]["move"] == "电光束"


def test_hp_observation_ready_emits_from_hp_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["turn_banner", "generic"]:
                return [[], []]
            assert kinds == ["generic", "generic", "generic", "generic"]
            return [
                [OcrToken("大嘴鸥", 0.9, (0, 0, 10, 10)), OcrToken("167/167", 0.9, (0, 0, 10, 10))],
                [],
                [OcrToken("袋兽", 0.9, (0, 0, 10, 10)), OcrToken("29%", 0.9, (0, 0, 10, 10))],
                [],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    batches: list[dict] = []
    s.hpObservationReady.connect(payloads.append)
    s.hpObservationBatchReady.connect(batches.append)

    s.process_frame(0, 0.0, _bgr())

    assert len(payloads) == 2
    assert len(batches) == 1
    assert len(batches[0]["observations"]) == 2
    assert payloads[0]["current_hp"] == 167
    assert payloads[1]["percent"] == 29


def test_hp_bar_fallback_keeps_ocr_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    crop = np.zeros((40, 200, 3), dtype=np.uint8)
    crop[24:28, 60:118] = (0, 220, 255)

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: crop)

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["turn_banner", "generic"]:
                return [[], []]
            assert kinds == ["generic", "generic", "generic", "generic"]
            return [
                [OcrToken("袋兽", 0.9, (0, 0, 10, 10))],
                [],
                [],
                [],
            ]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())
    payloads: list[dict] = []
    s.hpObservationReady.connect(payloads.append)

    s.process_frame(0, 0.0, _bgr())

    assert payloads
    assert payloads[0]["pokemon"] == "袋兽"
    assert payloads[0]["percent"] == 53
    assert payloads[0]["raw_text"] == ["袋兽", "hp-bar-estimate:58/110"]


def test_hp_scan_is_throttled(monkeypatch: pytest.MonkeyPatch) -> None:
    from pokemon_recorder.live import stream_ocr as mod
    from pokemon_recorder.pipeline.ocr import OcrToken

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("BATTLE_TURN", 0.9))
    monkeypatch.setattr(mod, "crop_turn_banner", lambda bgr: bgr)
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)
    calls = {"hp": 0}

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            if kinds == ["turn_banner", "generic"]:
                return [[], []]
            calls["hp"] += 1
            return [[OcrToken("100%", 0.9, (0, 0, 10, 10))], [], [], []]

    s = mod.StreamingTurnExtractor(ocr_fps=4.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())

    for idx, ts in enumerate([0.0, 0.25, 0.5, 0.75]):
        s.process_frame(idx, ts, _bgr())

    assert calls["hp"] == 1


def test_action_select_does_not_start_new_hp_scan_when_battle_inactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pokemon_recorder.live import stream_ocr as mod

    monkeypatch.setattr(mod, "classify", lambda _bgr: ("ACTION_SELECT", 0.9))
    monkeypatch.setattr(mod, "crop_live_hp_slot", lambda bgr, side, slot: bgr)
    calls = {"ocr": 0}

    class _StubOcrEngine:
        def recognize_batch(self, crops, kinds=None):
            calls["ocr"] += 1
            return [[] for _ in crops]

    s = mod.StreamingTurnExtractor(ocr_fps=2.0)
    monkeypatch.setattr(s, "_ensure_ocr", lambda: _StubOcrEngine())

    s.process_frame(0, 0.0, _bgr())
    s.process_frame(1, 0.5, _bgr())

    assert calls["ocr"] == 0
