from __future__ import annotations

from pokemon_recorder.live.events import LiveHpObservation
from pokemon_recorder.live.state import LiveBattleStateReducer


def _hp(
    frame: int,
    value: int | None = None,
    *,
    percent: int | None = None,
    side: str = "player2",
    slot: str = "active",
    name: str | None = "袋兽",
) -> LiveHpObservation:
    return LiveHpObservation(
        frame_index=frame,
        timestamp=frame / 30.0,
        side=side,  # type: ignore[arg-type]
        slot=slot,  # type: ignore[arg-type]
        pokemon=name,
        current_hp=value,
        max_hp=100 if value is not None else None,
        percent=percent if percent is not None else value,
        confidence=0.9,
        raw_text=[f"{value}/100" if value is not None else f"{percent}%"],
    )


def _damage(value: int = 29) -> dict:
    return {
        "kind": "damage",
        "frame_index": 20,
        "timestamp": 2.0,
        "damage": value,
        "actor": "大嘴鸥",
        "move": "暴风",
        "raw_text": [f"造成 {value} 伤害"],
    }


def _switch(
    name: str | None = "风妖精",
    *,
    side: str = "player1",
    slot: str = "ally",
    nickname: str | None = None,
) -> dict:
    return {
        "kind": "switch",
        "frame_index": 20,
        "timestamp": 2.0,
        "actor": name,
        "nickname": nickname,
        "side": side,
        "slot": slot,
        "raw_text": ["上吧！", name or nickname or ""],
    }


def test_hp_observation_updates_slot_state() -> None:
    reducer = LiveBattleStateReducer()

    snapshot = reducer.add_hp_observation(_hp(10, 100).as_payload())

    assert snapshot.slots[0].side == "player2"
    assert snapshot.slots[0].slot == "active"
    assert snapshot.slots[0].pokemon == "袋兽"
    assert snapshot.slots[0].current_hp == 100


def test_damage_links_to_matching_hp_drop() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, 100).as_payload())
    reducer.add_semantic_event(_damage(29))

    snapshot = reducer.add_hp_observation(_hp(90, 71).as_payload())

    assert snapshot.damage_links[-1].status == "resolved"
    assert snapshot.damage_links[-1].target_name == "袋兽"
    assert snapshot.slots[0].last_damage == 29


def test_damage_without_unique_hp_drop_is_unresolved_or_ambiguous() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observations([
        _hp(10, 100, side="player2", slot="active", name="袋兽"),
        _hp(10, 100, side="player2", slot="ally", name="狠辣椒"),
    ])
    reducer.add_semantic_event(_damage(29))

    snapshot = reducer.add_hp_observations([
        _hp(90, 71, side="player2", slot="active", name="袋兽"),
        _hp(90, 71, side="player2", slot="ally", name="狠辣椒"),
    ])

    assert snapshot.damage_links[-1].status == "ambiguous"
    assert snapshot.damage_links[-1].target_name is None


def test_same_frame_batch_keeps_simultaneous_drops_ambiguous() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observations([
        _hp(10, 100, side="player2", slot="active", name="袋兽"),
        _hp(10, 100, side="player2", slot="ally", name="狠辣椒"),
    ])
    reducer.add_semantic_event(_damage(29))

    snapshot = reducer.add_hp_observations([
        _hp(90, 71, side="player2", slot="active", name="袋兽"),
        _hp(90, 71, side="player2", slot="ally", name="狠辣椒"),
    ])

    assert snapshot.damage_links[-1].status == "ambiguous"


def test_percentage_only_ko_hint_is_percentage_based() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, None, percent=100).as_payload())
    reducer.add_semantic_event(_damage(29))

    snapshot = reducer.add_hp_observation(_hp(90, None, percent=71).as_payload())

    assert snapshot.damage_links[-1].status == "resolved"
    assert snapshot.damage_links[-1].ko_hint == "percentage-only"
    assert snapshot.slots[0].current_hp is None


def test_percent_only_observation_clears_stale_exact_hp() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, 88).as_payload())

    snapshot = reducer.add_hp_observation(_hp(90, None, percent=50).as_payload())

    assert snapshot.slots[0].current_hp is None
    assert snapshot.slots[0].max_hp is None
    assert snapshot.slots[0].percent == 50


def test_exact_hp_change_is_reported_in_snapshot() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, 100).as_payload())

    snapshot = reducer.add_hp_observation(_hp(90, 71).as_payload())

    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].delta == -29
    assert snapshot.hp_changes[0].current_hp == 71


def test_hp_change_uses_previous_slot_name_when_current_observation_has_no_name() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, None, percent=100, name="袋兽").as_payload())

    snapshot = reducer.add_hp_observation(_hp(90, None, percent=91, name=None).as_payload())

    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].pokemon == "袋兽"
    assert snapshot.slots[0].pokemon == "袋兽"


def test_switch_event_names_slot_before_bar_only_hp_change() -> None:
    reducer = LiveBattleStateReducer()
    first = _hp(10, None, percent=69, side="player1", slot="ally", name=None)
    second = _hp(90, None, percent=77, side="player1", slot="ally", name=None)
    third = _hp(120, None, percent=91, side="player1", slot="ally", name=None)
    for observation in (first, second, third):
        observation.confidence = 0.58

    reducer.add_hp_observation(first.as_payload())
    reducer.add_semantic_event(_switch("风妖精", side="player1", slot="ally"))
    reset_snapshot = reducer.add_hp_observation(second.as_payload())
    snapshot = reducer.add_hp_observation(third.as_payload())

    assert reset_snapshot.hp_changes == []
    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].pokemon == "风妖精"
    assert snapshot.slots[0].pokemon == "风妖精"


def test_switch_event_nickname_names_slot_without_guessing_species() -> None:
    reducer = LiveBattleStateReducer()
    first = _hp(10, None, percent=52, side="player2", slot="active", name=None)
    second = _hp(90, None, percent=87, side="player2", slot="active", name=None)
    third = _hp(120, None, percent=70, side="player2", slot="active", name=None)
    for observation in (first, second, third):
        observation.confidence = 0.58

    reducer.add_hp_observation(first.as_payload())
    reducer.add_semantic_event(
        _switch(None, side="player2", slot="active", nickname="Aquamarine")
    )
    reset_snapshot = reducer.add_hp_observation(second.as_payload())
    snapshot = reducer.add_hp_observation(third.as_payload())

    assert reset_snapshot.hp_changes == []
    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].pokemon is None
    assert snapshot.hp_changes[0].nickname == "Aquamarine"
    assert snapshot.slots[0].pokemon is None
    assert snapshot.slots[0].nickname == "Aquamarine"


def test_low_confidence_percent_jitter_is_suppressed() -> None:
    reducer = LiveBattleStateReducer()
    first = _hp(10, None, percent=100)
    second = _hp(90, None, percent=93)
    first.confidence = 0.58
    second.confidence = 0.58
    reducer.add_hp_observation(first.as_payload())

    snapshot = reducer.add_hp_observation(second.as_payload())

    assert snapshot.hp_changes == []


def test_low_confidence_accumulated_percent_drop_is_reported() -> None:
    reducer = LiveBattleStateReducer()
    first = _hp(10, None, percent=100)
    second = _hp(60, None, percent=96)
    third = _hp(90, None, percent=91)
    first.confidence = 0.58
    second.confidence = 0.58
    third.confidence = 0.58
    reducer.add_hp_observation(first.as_payload())
    jitter = reducer.add_hp_observation(second.as_payload())

    snapshot = reducer.add_hp_observation(third.as_payload())

    assert jitter.hp_changes == []
    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].delta == -9
    assert snapshot.hp_changes[0].mode == "percent"


def test_hp_recovery_is_reported() -> None:
    reducer = LiveBattleStateReducer()
    reducer.add_hp_observation(_hp(10, None, percent=40).as_payload())

    snapshot = reducer.add_hp_observation(_hp(90, None, percent=70).as_payload())

    assert len(snapshot.hp_changes) == 1
    assert snapshot.hp_changes[0].delta == 30


def test_reported_hp_change_resets_baseline() -> None:
    reducer = LiveBattleStateReducer()
    first = _hp(10, None, percent=100)
    second = _hp(60, None, percent=91)
    third = _hp(90, None, percent=86)
    for observation in (first, second, third):
        observation.confidence = 0.58
    reducer.add_hp_observation(first.as_payload())
    first_drop = reducer.add_hp_observation(second.as_payload())
    next_jitter = reducer.add_hp_observation(third.as_payload())

    assert len(first_drop.hp_changes) == 1
    assert next_jitter.hp_changes == []
