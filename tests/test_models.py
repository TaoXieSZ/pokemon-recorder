"""Tests for domain models — round-trip, typed tuple, extra='forbid'."""

from __future__ import annotations

from datetime import datetime

import pytest
from pydantic import ValidationError

from pokemon_recorder.domain.models import (
    BattleRecord,
    Pokemon,
    Team,
    Turn,
    VideoSource,
    deterministic_id,
)


def _make_record() -> BattleRecord:
    video = VideoSource(
        path="/tmp/test.mp4",
        fps=30.0,
        resolution=(1920, 1080),
        duration_seconds=120.0,
        downloaded_from=None,
    )
    poke = Pokemon(name="Pikachu", owner_team="player1", confidence=0.95)
    team = Team(label="player1", pokemon=[poke])
    turn = Turn(
        index=1,
        actor_pokemon="Pikachu",
        move="Thunderbolt",
        target_pokemon="Garchomp",
        damage=87,
        crit_flag=False,
        miss_flag=False,
        faint_event=None,
        frame_range=(0, 12),
        confidence=0.9,
    )
    return BattleRecord(
        id="test-00000000",
        video=video,
        start_frame=0,
        end_frame=3600,
        teams=[team],
        turns=[turn],
        winner="player1",
        generated_at=datetime(2026, 4, 25, 12, 0, 0),
    )


def test_round_trip_equality() -> None:
    original = _make_record()
    json_str = original.model_dump_json()
    loaded = BattleRecord.model_validate_json(json_str)
    assert loaded == original


def test_frame_range_is_tuple_after_round_trip() -> None:
    original = _make_record()
    json_str = original.model_dump_json()
    loaded = BattleRecord.model_validate_json(json_str)
    assert isinstance(loaded.turns[0].frame_range, tuple), (
        "frame_range must deserialise as tuple, not list"
    )
    assert loaded.turns[0].frame_range == (0, 12)


def test_extra_forbid_raises_on_unknown_field() -> None:
    with pytest.raises(ValidationError):
        Pokemon(
            name="Pikachu",
            owner_team="player1",
            unknown_field="should_fail",  # type: ignore[call-arg]
        )


def test_extra_forbid_on_battle_record() -> None:
    record = _make_record()
    data = record.model_dump()
    data["unexpected_key"] = "boom"
    with pytest.raises(ValidationError):
        BattleRecord.model_validate(data)


def test_deterministic_id_format() -> None:
    assert deterministic_id("foo.mp4", 1234) == "foo-00001234"


def test_deterministic_id_strips_extension() -> None:
    assert deterministic_id("BV12YowBoEnk.mp4", 0) == "BV12YowBoEnk-00000000"


def test_team_max_six_pokemon() -> None:
    seven = [Pokemon(name=f"P{i}", owner_team="player1") for i in range(7)]
    with pytest.raises(ValidationError):
        Team(label="player1", pokemon=seven)


def test_turn_game_turn_default() -> None:
    """Turn.game_turn defaults to 1."""
    turn = Turn(
        index=0,
        actor_pokemon=None,
        move=None,
        target_pokemon=None,
        damage=None,
        frame_range=(0, 10),
    )
    assert turn.game_turn == 1


def test_turn_game_turn_round_trip() -> None:
    """game_turn survives JSON round-trip."""
    original = _make_record()
    # Patch the turn to have game_turn=3
    turn = original.turns[0]
    turn_data = turn.model_dump()
    turn_data["game_turn"] = 3
    new_turn = Turn.model_validate(turn_data)
    assert new_turn.game_turn == 3
    json_str = new_turn.model_dump_json()
    reloaded = Turn.model_validate_json(json_str)
    assert reloaded.game_turn == 3


def test_team_selected_indices_round_trip() -> None:
    """selected_indices survives JSON round-trip."""
    poke0 = Pokemon(name="Pikachu", owner_team="player1")
    poke1 = Pokemon(name="Charizard", owner_team="player1")
    team = Team(label="player1", pokemon=[poke0, poke1], selected_indices=[0, 1])
    json_str = team.model_dump_json()
    loaded = Team.model_validate_json(json_str)
    assert loaded.selected_indices == [0, 1]


def test_team_selected_indices_out_of_range() -> None:
    """selected_indices with out-of-range index must raise ValidationError."""
    poke = Pokemon(name="Pikachu", owner_team="player1")
    with pytest.raises(ValidationError):
        Team(label="player1", pokemon=[poke], selected_indices=[5])


def test_team_selected_indices_too_many() -> None:
    """selected_indices with more than 4 entries must raise ValidationError."""
    poke = [Pokemon(name=f"P{i}", owner_team="player1") for i in range(6)]
    with pytest.raises(ValidationError):
        Team(label="player1", pokemon=poke, selected_indices=[0, 1, 2, 3, 4])


def test_team_selected_computed_field() -> None:
    """Team.selected returns the correct Pokemon subset."""
    p0 = Pokemon(name="Pikachu", owner_team="player1")
    p1 = Pokemon(name="Charizard", owner_team="player1")
    p2 = Pokemon(name="Garchomp", owner_team="player1")
    team = Team(label="player1", pokemon=[p0, p1, p2], selected_indices=[0, 2])
    assert team.selected == [p0, p2]


def test_team_uncertain_default_false() -> None:
    """Team.uncertain defaults to False."""
    team = Team(label="player1")
    assert team.uncertain is False


def test_turn_narrative_events_default_empty() -> None:
    """Turn.narrative_events defaults to empty list."""
    turn = Turn(
        index=0,
        actor_pokemon=None,
        move=None,
        target_pokemon=None,
        damage=None,
        frame_range=(0, 10),
    )
    assert turn.narrative_events == []


def test_turn_narrative_events_round_trip() -> None:
    """narrative_events survives JSON round-trip."""
    turn = Turn(
        index=0,
        actor_pokemon=None,
        move=None,
        target_pokemon=None,
        damage=None,
        frame_range=(0, 10),
        narrative_events=["AASO派出了班基拉斯", "效果绝佳！"],
    )
    json_str = turn.model_dump_json()
    reloaded = Turn.model_validate_json(json_str)
    assert reloaded.narrative_events == ["AASO派出了班基拉斯", "效果绝佳！"]


def test_turn_weather_terrain_mega_events_default_empty() -> None:
    """weather_events, terrain_events, and mega_events default to empty lists."""
    turn = Turn(
        index=0,
        actor_pokemon=None,
        move=None,
        target_pokemon=None,
        damage=None,
        frame_range=(0, 10),
    )
    assert turn.weather_events == []
    assert turn.terrain_events == []
    assert turn.mega_events == []


def test_turn_weather_terrain_mega_events_round_trip() -> None:
    """weather_events, terrain_events, and mega_events survive JSON round-trip."""
    turn = Turn(
        index=0,
        actor_pokemon="沙奈朵",
        move="精神强念",
        target_pokemon=None,
        damage=None,
        frame_range=(0, 10),
        weather_events=["沙尘暴正在咆哮！"],
        terrain_events=["脚下出现了精神场地！"],
        mega_events=["喷火龙进行了超级进化！"],
    )
    json_str = turn.model_dump_json()
    reloaded = Turn.model_validate_json(json_str)
    assert reloaded.weather_events == ["沙尘暴正在咆哮！"]
    assert reloaded.terrain_events == ["脚下出现了精神场地！"]
    assert reloaded.mega_events == ["喷火龙进行了超级进化！"]


def test_battle_record_all_weather_terrain_mega_round_trip() -> None:
    """BattleRecord event rollups survive JSON round-trip."""
    record = _make_record()
    data = record.model_dump()
    data["all_weather_events"] = ["沙尘暴正在咆哮！"]
    data["all_terrain_events"] = ["脚下出现了精神场地！"]
    data["all_mega_events"] = ["喷火龙进行了超级进化！"]
    # Must also supply the new Turn fields (default empty lists are fine)
    for turn in data["turns"]:
        turn.setdefault("weather_events", [])
        turn.setdefault("terrain_events", [])
        turn.setdefault("mega_events", [])
    loaded = BattleRecord.model_validate(data)
    assert loaded.all_weather_events == ["沙尘暴正在咆哮！"]
    assert loaded.all_terrain_events == ["脚下出现了精神场地！"]
    assert loaded.all_mega_events == ["喷火龙进行了超级进化！"]
    json_str = loaded.model_dump_json()
    reloaded = BattleRecord.model_validate_json(json_str)
    assert reloaded.all_weather_events == ["沙尘暴正在咆哮！"]
    assert reloaded.all_terrain_events == ["脚下出现了精神场地！"]
    assert reloaded.all_mega_events == ["喷火龙进行了超级进化！"]
