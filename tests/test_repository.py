"""Tests for storage repository — round-trip, Markdown output, list_battles."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pokemon_recorder.domain.models import (
    BattleRecord,
    Pokemon,
    Team,
    Turn,
    VideoSource,
)
from pokemon_recorder.storage.repository import list_battles, load_battle, save_battle


def _make_record(
    battle_id: str = "test-00000001",
    start_frame: int = 100,
    generated_at: datetime | None = None,
    move: str = "Thunderbolt",
    turn_index: int = 1,
) -> BattleRecord:
    if generated_at is None:
        generated_at = datetime(2026, 4, 25, 12, 0, 0)
    video = VideoSource(
        path="/tmp/replay.mp4",
        fps=30.0,
        resolution=(1920, 1080),
        duration_seconds=180.0,
    )
    poke = Pokemon(name="Pikachu", owner_team="player1")
    team = Team(label="player1", pokemon=[poke])
    turn = Turn(
        index=turn_index,
        actor_pokemon="Pikachu",
        move=move,
        target_pokemon="Garchomp",
        damage=87,
        frame_range=(0, 12),
        confidence=0.9,
    )
    return BattleRecord(
        id=battle_id,
        video=video,
        start_frame=start_frame,
        end_frame=start_frame + 900,
        teams=[team],
        turns=[turn],
        winner="player1",
        generated_at=generated_at,
    )


def test_round_trip(tmp_path: Path) -> None:
    original = _make_record()
    json_path, _md_path = save_battle(original, tmp_path)
    loaded = load_battle(json_path)
    assert loaded == original


def test_frame_range_tuple_after_round_trip(tmp_path: Path) -> None:
    original = _make_record()
    json_path, _ = save_battle(original, tmp_path)
    loaded = load_battle(json_path)
    assert isinstance(loaded.turns[0].frame_range, tuple)
    assert loaded.turns[0].frame_range == (0, 12)


def test_markdown_file_exists(tmp_path: Path) -> None:
    record = _make_record(move="Thunderbolt", turn_index=3)
    _, md_path = save_battle(record, tmp_path)
    assert md_path.exists()
    content = md_path.read_text(encoding="utf-8")
    # Turn index and move name should both appear in the Markdown
    assert "3" in content
    assert "Thunderbolt" in content


def test_markdown_contains_all_turns(tmp_path: Path) -> None:
    record = _make_record()
    _, md_path = save_battle(record, tmp_path)
    content = md_path.read_text(encoding="utf-8")
    assert "Total turns: 1" in content


def test_markdown_contains_mega_events(tmp_path: Path) -> None:
    record = _make_record()
    record.turns[0].mega_events.append("喷火龙进行了超级进化！")
    _, md_path = save_battle(record, tmp_path)
    content = md_path.read_text(encoding="utf-8")
    assert "mega:喷火龙进行了超级进化！" in content


def test_list_battles_sort_order(tmp_path: Path) -> None:
    earlier = _make_record(
        battle_id="early-00000100",
        start_frame=100,
        generated_at=datetime(2026, 4, 24, 10, 0, 0),
    )
    later = _make_record(
        battle_id="later-00000200",
        start_frame=200,
        generated_at=datetime(2026, 4, 25, 12, 0, 0),
    )
    save_battle(earlier, tmp_path)
    save_battle(later, tmp_path)

    battles = list_battles(tmp_path)
    assert len(battles) == 2
    # Most recent first
    assert battles[0].id == "later-00000200"
    assert battles[1].id == "early-00000100"


def test_list_battles_empty(tmp_path: Path) -> None:
    assert list_battles(tmp_path) == []
