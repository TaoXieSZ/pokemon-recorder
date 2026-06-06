from __future__ import annotations

import json

from pokemon_recorder.live.session import LiveSessionRecorder


def _raw_payload() -> dict:
    return {"frame_index": 100, "timestamp": 3.3, "texts": ["铝钢桥龙使出了", "电光束！"]}


def _event_payload() -> dict:
    return {
        "kind": "move_used",
        "frame_index": 100,
        "timestamp": 3.3,
        "raw_text": ["铝钢桥龙使出了", "电光束！"],
        "actor": "铝钢桥龙",
        "move": "电光束",
        "damage": 42,
        "uncertain": False,
    }


def _hp_payload() -> dict:
    return {
        "frame_index": 101,
        "timestamp": 3.4,
        "side": "player2",
        "slot": "active",
        "pokemon": "袋兽",
        "current_hp": None,
        "max_hp": None,
        "percent": 29,
        "confidence": 0.9,
        "raw_text": ["袋兽", "29%"],
    }


def _damage_link_payload() -> dict:
    return {
        "frame_index": 102,
        "timestamp": 3.5,
        "damage": 42,
        "actor": "铝钢桥龙",
        "move": "电光束",
        "target_side": "player2",
        "target_slot": "active",
        "target_name": "袋兽",
        "status": "resolved",
        "ko_hint": "percentage-only",
        "raw_text": ["造成 42 伤害"],
    }


def _state_snapshot_payload() -> dict:
    return {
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
        "hp_changes": [],
        "damage_links": [],
    }


def _actorless_stat_payload() -> dict:
    return {
        "kind": "stat_change",
        "frame_index": 40935,
        "timestamp": 1364.5,
        "raw_text": ["对手的の的", "速度降低了"],
        "effect": "速度降低了",
        "uncertain": True,
    }


def test_session_records_raw_and_semantic_events(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_raw_text(_raw_payload())
    recorder.add_semantic_event(_event_payload())

    assert recorder.current is not None
    assert recorder.current.raw_lines[0].text == "铝钢桥龙使出了"
    assert recorder.current.semantic_events[0].damage == 42


def test_new_battle_rollover_saves_previous_session(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_raw_text(_raw_payload())

    saved = recorder.start_battle(200, 6.0)

    assert saved is not None
    assert (saved / "session.json").exists()
    assert (saved / "transcript.md").exists()
    assert recorder.current is not None
    assert recorder.current.start_frame == 200
    assert recorder.current.raw_lines == []


def test_empty_session_not_written(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)

    saved = recorder.start_battle(200, 6.0)

    assert saved is None
    assert list(tmp_path.iterdir()) == []


def test_transcript_markdown_contains_damage_and_raw_fallback(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_raw_text(_raw_payload())
    recorder.add_semantic_event(_event_payload())

    saved = recorder.save_current()
    assert saved is not None
    session = json.loads((saved / "session.json").read_text(encoding="utf-8"))
    markdown = (saved / "transcript.md").read_text(encoding="utf-8")

    assert session["semantic_events"][0]["damage"] == 42
    assert "造成 42 伤害" in markdown
    assert "铝钢桥龙使出了" in markdown


def test_session_records_hp_observations_and_damage_links(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)

    recorder.add_hp_observation(_hp_payload())
    recorder.add_damage_link(_damage_link_payload())

    assert recorder.current is not None
    assert recorder.current.hp_observations[0].percent == 29
    assert recorder.current.damage_links[0].status == "resolved"


def test_transcript_contains_hp_state_summary(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_hp_observation(_hp_payload())
    recorder.add_damage_link(_damage_link_payload())

    saved = recorder.save_current()
    assert saved is not None
    markdown = (saved / "transcript.md").read_text(encoding="utf-8")

    assert "HP 29%" in markdown
    assert "ko=percentage-only" in markdown


def test_transcript_contains_hp_changes_from_snapshots(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    snapshot = _state_snapshot_payload()
    snapshot["hp_changes"] = [
        {
            "frame_index": 40935,
            "timestamp": 1364.5,
            "side": "player2",
            "slot": "active",
            "pokemon": "钢铠鸦",
            "previous_percent": 77,
            "percent": 48,
            "delta": -29,
            "mode": "percent",
            "confidence": 0.9,
            "raw_text": ["48%"],
        }
    ]
    recorder.start_battle(90, 3.0)
    recorder.add_state_snapshot(snapshot)

    saved = recorder.save_current()

    assert saved is not None
    markdown = (saved / "transcript.md").read_text(encoding="utf-8")
    assert "HP -29%" in markdown
    assert "77%->48%" in markdown


def test_transcript_uses_nickname_fallback_for_hp_changes(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    snapshot = _state_snapshot_payload()
    snapshot["slots"][0]["pokemon"] = None
    snapshot["slots"][0]["nickname"] = "Aquamarine"
    snapshot["hp_changes"] = [
        {
            "frame_index": 40935,
            "timestamp": 1364.5,
            "side": "player2",
            "slot": "active",
            "pokemon": None,
            "nickname": "Aquamarine",
            "previous_percent": 87,
            "percent": 70,
            "delta": -17,
            "mode": "percent",
            "confidence": 0.58,
            "raw_text": ["70%"],
        }
    ]
    recorder.start_battle(90, 3.0)
    recorder.add_semantic_event(
        {
            "kind": "switch",
            "frame_index": 4374,
            "timestamp": 874.8,
            "raw_text": ["Raaf派出了Aquamarine"],
            "nickname": "Aquamarine",
            "side": "player2",
            "slot": "active",
            "effect": "send_out",
            "uncertain": True,
        }
    )
    recorder.add_state_snapshot(snapshot)

    saved = recorder.save_current()

    assert saved is not None
    markdown = (saved / "transcript.md").read_text(encoding="utf-8")
    assert "switch Aquamarine? send_out (uncertain)" in markdown
    assert "Aquamarine? HP -17%" in markdown


def test_session_resolves_actorless_opponent_stat_change_from_prior_state(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_state_snapshot(_state_snapshot_payload())
    recorder.add_semantic_event(_actorless_stat_payload())

    assert recorder.current is not None
    event = recorder.current.semantic_events[0]
    assert event.actor == "钢铠鸦"
    assert event.effect == "速度降低了"
    assert event.uncertain is False


def test_session_resolves_pending_actorless_stat_change_when_state_arrives(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    recorder.start_battle(90, 3.0)
    recorder.add_semantic_event(_actorless_stat_payload())
    recorder.add_state_snapshot(_state_snapshot_payload())

    assert recorder.current is not None
    event = recorder.current.semantic_events[0]
    assert event.actor == "钢铠鸦"
    assert event.uncertain is False


def test_session_keeps_actorless_stat_change_uncertain_without_confident_name(tmp_path) -> None:
    recorder = LiveSessionRecorder(tmp_path)
    snapshot = _state_snapshot_payload()
    snapshot["slots"][0]["confidence"] = 0.58
    recorder.start_battle(90, 3.0)
    recorder.add_semantic_event(_actorless_stat_payload())
    recorder.add_state_snapshot(snapshot)

    assert recorder.current is not None
    event = recorder.current.semantic_events[0]
    assert event.actor is None
    assert event.uncertain is True
