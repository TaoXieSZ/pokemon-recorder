"""ReplayOverlay smoke test — verifies widgets compose without crashing.

pytest-qt is an opt-in dev dep ([dev] extra). The test is skipped if
pytest-qt is missing so CI on minimal installs stays green.
"""

from __future__ import annotations

import numpy as np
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


def test_preview_window_embeds_video_and_log(qtbot) -> None:
    from pokemon_recorder.live.overlay import CapturePreviewWindow

    window = CapturePreviewWindow(default_size=(0, 0, 960, 540))
    qtbot.addWidget(window)

    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:, :, 1] = 180
    window.update_preview_frame(12, 0.4, frame)
    window.log._on_turn(_stub_turn(0))

    assert window._video.pixmap() is not None
    assert len(window.log._turn_blocks) == 1


def test_overlay_renders_raw_ocr_blocks(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_raw_text(
        {
            "frame_index": 100,
            "timestamp": 3.3,
            "texts": ["大嘴鸥使出了暴风！", "效果绝佳！"],
        }
    )

    assert len(overlay._raw_blocks) == 1


def test_overlay_replaces_raw_ocr_with_semantic_event_for_same_frame(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_raw_text(
        {
            "frame_index": 100,
            "timestamp": 3.3,
            "texts": ["大嘴鸥使出了暴风！", "效果绝佳！"],
        }
    )
    overlay._on_semantic_event(
        {
            "kind": "move_used",
            "frame_index": 100,
            "timestamp": 3.3,
            "raw_text": ["大嘴鸥使出了暴风！", "效果绝佳！"],
            "actor": "大嘴鸥",
            "move": "暴风",
        }
    )

    assert len(overlay._raw_blocks) == 0
    assert len(overlay._semantic_blocks) == 1


def test_overlay_hides_partial_stat_raw_noise(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_raw_text({"frame_index": 100, "timestamp": 3.3, "texts": ["攻是高了"]})

    assert len(overlay._raw_blocks) == 0


def test_overlay_filters_partial_stat_noise_from_mixed_raw_payload(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_raw_text(
        {"frame_index": 100, "timestamp": 3.3, "texts": ["攻是高了", "命中要害！"]}
    )

    assert len(overlay._raw_blocks) == 1
    labels = overlay._raw_blocks[0].findChildren(type(overlay._handle._status))
    assert any("命中要害" in label.text() for label in labels)
    assert not any("攻是高了" in label.text() for label in labels)


def test_overlay_replaces_cross_frame_raw_ocr_with_semantic_event(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_raw_text({"frame_index": 100, "timestamp": 3.0, "texts": ["铝钢桥龙使出了"]})
    overlay._on_raw_text({"frame_index": 101, "timestamp": 3.5, "texts": ["电光束！"]})
    overlay._on_semantic_event(
        {
            "kind": "move_used",
            "frame_index": 101,
            "timestamp": 3.5,
            "raw_text": ["铝钢桥龙使出了", "电光束！"],
            "actor": "铝钢桥龙",
            "move": "电光束",
        }
    )

    assert len(overlay._raw_blocks) == 0
    assert len(overlay._semantic_blocks) == 1


def test_overlay_coalesces_damage_event_already_shown_on_move(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    move_payload = {
        "kind": "move_used",
        "frame_index": 100,
        "timestamp": 3.3,
        "raw_text": ["大嘴鸥使出了暴风！造成 42 伤害"],
        "actor": "大嘴鸥",
        "move": "暴风",
        "target": "狠辣椒",
        "damage": 42,
    }
    damage_payload = {**move_payload, "kind": "damage"}
    overlay._on_semantic_event(move_payload)
    overlay._on_semantic_event(damage_payload)

    assert len(overlay._semantic_blocks) == 1


def test_overlay_clears_previous_battle_on_new_battle_started(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_battle_started(100, 3.3)
    overlay._on_turn(_stub_turn(0))
    overlay._on_raw_text({"frame_index": 101, "timestamp": 3.4, "texts": ["raw"]})
    overlay._on_semantic_event(
        {
            "kind": "move_used",
            "frame_index": 102,
            "timestamp": 3.5,
            "raw_text": ["铝钢桥龙使出了", "电光束！"],
            "actor": "铝钢桥龙",
            "move": "电光束",
        }
    )
    overlay.on_state_snapshot(
        {
            "frame_index": 103,
            "timestamp": 3.6,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "袋兽",
                    "percent": 29,
                    "last_observed_frame": 103,
                    "last_observed_timestamp": 3.6,
                }
            ],
            "damage_links": [],
        }
    )

    overlay._on_battle_started(200, 6.6)

    assert len(overlay._turn_blocks) == 0
    assert len(overlay._raw_blocks) == 0
    assert len(overlay._semantic_blocks) == 0
    assert len(overlay._state_blocks) == 0
    assert len(overlay._battle_markers) == 1


def test_overlay_renders_damage_semantic_event(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_semantic_event(
        {
            "kind": "move_used",
            "frame_index": 100,
            "timestamp": 3.3,
            "raw_text": ["铝钢桥龙使出了", "电光束！", "造成 42 伤害"],
            "actor": "铝钢桥龙",
            "move": "电光束",
            "target": "袋兽",
            "damage": 42,
        }
    )

    assert len(overlay._semantic_blocks) == 1
    block = overlay._semantic_blocks[0]
    labels = block.findChildren(type(overlay._handle._status))
    assert any("造成 42 伤害" in label.text() for label in labels)


def test_overlay_renders_hp_state_panel(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay.on_state_snapshot(
        {
            "frame_index": 100,
            "timestamp": 3.3,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "袋兽",
                    "percent": 29,
                    "last_damage": 42,
                    "last_observed_frame": 100,
                    "last_observed_timestamp": 3.3,
                }
            ],
            "hp_changes": [
                {
                    "frame_index": 100,
                    "timestamp": 3.3,
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "袋兽",
                    "previous_percent": 58,
                    "percent": 29,
                    "delta": -29,
                    "mode": "percent",
                    "confidence": 0.9,
                    "raw_text": ["29%"],
                }
            ],
            "damage_links": [
                {
                    "frame_index": 101,
                    "timestamp": 3.4,
                    "damage": 42,
                    "target_name": "袋兽",
                    "status": "resolved",
                    "ko_hint": "percentage-only",
                }
            ],
        }
    )

    assert len(overlay._state_blocks) == 1
    labels = overlay._state_blocks[0].findChildren(type(overlay._handle._status))
    assert any("袋兽 29%" in label.text() for label in labels)
    assert any("HP -29%" in label.text() for label in labels)
    assert any("last hit 42" in label.text() for label in labels)


def test_overlay_renders_nickname_fallback_for_hp_state(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay.on_state_snapshot(
        {
            "frame_index": 120,
            "timestamp": 4.0,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": None,
                    "nickname": "Aquamarine",
                    "percent": 70,
                    "last_observed_frame": 120,
                    "last_observed_timestamp": 4.0,
                }
            ],
            "hp_changes": [
                {
                    "frame_index": 120,
                    "timestamp": 4.0,
                    "side": "player2",
                    "slot": "active",
                    "pokemon": None,
                    "nickname": "Aquamarine",
                    "previous_percent": 87,
                    "percent": 70,
                    "delta": -17,
                    "mode": "percent",
                }
            ],
            "damage_links": [],
        }
    )

    labels = overlay._state_blocks[0].findChildren(type(overlay._handle._status))
    assert any("Aquamarine? 70%" in label.text() for label in labels)
    assert any("Aquamarine?: HP -17%" in label.text() for label in labels)


def test_overlay_keeps_recent_hp_change_on_next_snapshot(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay.on_state_snapshot(
        {
            "frame_index": 100,
            "timestamp": 3.3,
            "slots": [],
            "hp_changes": [
                {
                    "frame_index": 100,
                    "timestamp": 3.3,
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "袋兽",
                    "previous_percent": 58,
                    "percent": 29,
                    "delta": -29,
                    "mode": "percent",
                }
            ],
            "damage_links": [],
        }
    )
    overlay.on_state_snapshot(
        {
            "frame_index": 130,
            "timestamp": 4.3,
            "slots": [],
            "hp_changes": [],
            "damage_links": [],
        }
    )

    labels = overlay._state_blocks[0].findChildren(type(overlay._handle._status))
    assert any("HP -29%" in label.text() for label in labels)


def test_overlay_scroll_stays_pinned_to_bottom(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 240))
    qtbot.addWidget(overlay)

    for idx in range(30):
        overlay._on_raw_text(
            {
                "frame_index": idx,
                "timestamp": idx / 2,
                "texts": [f"第{idx}条战斗日志"],
            }
        )

    bar = overlay._scroll.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.value() == bar.maximum(), timeout=1000)
    assert bar.value() == bar.maximum()


def test_overlay_renders_unknown_ko_hint_without_fake_number(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay.on_state_snapshot(
        {
            "frame_index": 100,
            "timestamp": 3.3,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "袋兽",
                    "percent": 29,
                    "last_observed_frame": 100,
                    "last_observed_timestamp": 3.3,
                }
            ],
            "damage_links": [
                {
                    "frame_index": 101,
                    "timestamp": 3.4,
                    "damage": 42,
                    "status": "unresolved",
                    "ko_hint": "unknown",
                }
            ],
        }
    )

    labels = overlay._state_blocks[0].findChildren(type(overlay._handle._status))
    assert any("target unknown" in label.text() for label in labels)
    assert not any("HP 42" in label.text() for label in labels)


def test_overlay_defers_actorless_stat_change_until_state_snapshot(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_semantic_event(
        {
            "kind": "stat_change",
            "frame_index": 40935,
            "timestamp": 1364.5,
            "raw_text": ["对手的の的", "速度降低了"],
            "actor": None,
            "effect": "速度降低了",
            "uncertain": True,
        }
    )

    assert len(overlay._semantic_blocks) == 0
    assert len(overlay._pending_context_events) == 1

    overlay.on_state_snapshot(
        {
            "frame_index": 40935,
            "timestamp": 1364.5,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "钢铠鸦",
                    "percent": 48,
                    "confidence": 0.95,
                    "last_observed_frame": 40935,
                    "last_observed_timestamp": 1364.5,
                }
            ],
            "damage_links": [],
        }
    )

    assert len(overlay._pending_context_events) == 0
    assert len(overlay._semantic_blocks) == 1
    labels = overlay._semantic_blocks[0].findChildren(type(overlay._handle._status))
    assert any("钢铠鸦" in label.text() and "速度降低了" in label.text() for label in labels)
    assert not any("不确定" in label.text() for label in labels)


def test_overlay_hides_actorless_stat_change_without_confident_name(qtbot) -> None:
    from pokemon_recorder.live.overlay import ReplayOverlay

    overlay = ReplayOverlay(default_size=(0, 0, 360, 640))
    qtbot.addWidget(overlay)

    overlay._on_semantic_event(
        {
            "kind": "stat_change",
            "frame_index": 40935,
            "timestamp": 1364.5,
            "raw_text": ["对手的の的", "速度降低了"],
            "actor": None,
            "effect": "速度降低了",
            "uncertain": True,
        }
    )
    overlay.on_state_snapshot(
        {
            "frame_index": 40935,
            "timestamp": 1364.5,
            "slots": [
                {
                    "side": "player2",
                    "slot": "active",
                    "pokemon": "钢铠鸦",
                    "percent": 48,
                    "confidence": 0.58,
                    "last_observed_frame": 40935,
                    "last_observed_timestamp": 1364.5,
                }
            ],
            "damage_links": [],
        }
    )

    assert len(overlay._semantic_blocks) == 0
    assert len(overlay._pending_context_events) == 1
