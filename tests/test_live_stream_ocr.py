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
    calls = {"classify": []}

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

    def fake_extract(*, turn_index: int, **_kwargs):
        return _StubTurn(turn_index)

    monkeypatch.setattr(mod, "_extract_turn_from_dense_frames", fake_extract)

    instance = mod.StreamingTurnExtractor(ocr_fps=2.0)
    return instance, fake_classify, calls


def _bgr() -> np.ndarray:
    return np.zeros((64, 96, 3), dtype=np.uint8)


def test_first_battle_turn_triggers_battle_started(streamer) -> None:
    s, _, _ = streamer
    received: list[tuple[int, float]] = []
    s.battleStarted.connect(lambda idx, ts: received.append((idx, ts)))

    s.process_frame(0, 0.0, _bgr())
    assert received == [(0, 0.0)], "battleStarted should fire on first BATTLE_TURN"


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
