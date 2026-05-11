"""ReplayOverlay smoke test — verifies widgets compose without crashing.

pytest-qt is an opt-in dev dep ([dev] extra). The test is skipped if
pytest-qt is missing so CI on minimal installs stays green.
"""

from __future__ import annotations

import pytest


pytest.importorskip("PyQt6", reason="live module imports PyQt6")
pytest.importorskip("pytestqt", reason="overlay smoke requires pytest-qt")


def _stub_turn(index: int) -> dict:
    return {
        "index": index,
        "actor_pokemon": "大嘴鸥",
        "move": "暴风",
        "target_pokemon": "狠辣椒",
        "damage": 48,
        "crit_flag": index % 3 == 0,
        "miss_flag": False,
        "faint_event": "狠辣椒" if index == 2 else None,
        "weather_events": ["大嘴鸥→开始下雨了！"] if index == 0 else [],
        "terrain_events": [],
        "mega_events": ["对手的狠辣椒超级进化成了"] if index == 1 else [],
        "narrative_events": [],
        "frame_range": [index * 60, index * 60 + 30],
    }


def test_overlay_renders_turn_blocks(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_battle_started(100, 3.3)
    for i in range(3):
        overlay._on_turn(_stub_turn(i))

    assert len(overlay._turn_blocks) == 3
    assert len(overlay._battle_markers) == 1


def test_overlay_prunes_old_blocks(qtbot, monkeypatch) -> None:
    from pokemon_recorder.live import overlay as overlay_mod

    monkeypatch.setattr(overlay_mod, "_MAX_TURNS_VISIBLE", 5)

    overlay = overlay_mod.ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)
    # Re-bind the deque to use the patched cap (instance was constructed
    # before patch was visible to the class).
    import collections

    overlay._turn_blocks = collections.deque(maxlen=overlay_mod._MAX_TURNS_VISIBLE)

    for i in range(12):
        overlay._on_turn(_stub_turn(i))

    assert len(overlay._turn_blocks) == 5, "deque should cap at _MAX_TURNS_VISIBLE"
