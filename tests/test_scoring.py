"""Tests for scoring.py — Step 12.5."""

from __future__ import annotations

from datetime import datetime


from pokemon_recorder.domain.models import (
    BattleRecord,
    Pokemon,
    Team,
    Turn,
    VideoSource,
)
from pokemon_recorder.scoring import ScoreReport, score_against_ground_truth


def _video() -> VideoSource:
    return VideoSource(
        path="/fake/video.mp4",
        fps=30.0,
        resolution=(1920, 1080),
        duration_seconds=600.0,
    )


def _record(turns: list[Turn], teams: list[Team] | None = None) -> BattleRecord:
    return BattleRecord(
        id="test-00000100",
        video=_video(),
        start_frame=100,
        end_frame=5000,
        teams=teams or [],
        turns=turns,
        winner=None,
        generated_at=datetime(2026, 1, 1),
    )


def _turn(index: int, move: str, damage: int, crit: bool = False, miss: bool = False, faint: str | None = None) -> Turn:
    return Turn(
        index=index,
        actor_pokemon="Charizard",
        move=move,
        target_pokemon="Blastoise",
        damage=damage,
        crit_flag=crit,
        miss_flag=miss,
        faint_event=faint,
        frame_range=(index * 100, index * 100 + 50),
        confidence=0.9,
        uncertain=False,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_perfect_score() -> None:
    """Perfectly matching record and expected → aggregate == 1.0."""
    turns = [
        _turn(0, "Flamethrower", 120),
        _turn(1, "Surf", 95, crit=False, miss=False),
    ]
    record = _record(turns)

    expected = {
        "start_frame": 100,
        "end_frame": 5000,
        "teams": [],
        "turns": [
            {"index": 0, "actor": "Charizard", "move": "Flamethrower", "damage": 120, "crit": False, "miss": False, "faint": None},
            {"index": 1, "actor": "Charizard", "move": "Surf", "damage": 95, "crit": False, "miss": False, "faint": None},
        ],
    }

    report = score_against_ground_truth(record, expected)
    assert report.aggregate == 1.0, f"Expected 1.0, got {report.aggregate}\n{report.details}"


def test_one_move_mismatch() -> None:
    """One wrong move lowers aggregate and decrements move_match."""
    turns = [
        _turn(0, "Flamethrower", 120),
        _turn(1, "Splash", 0),  # wrong — expected Surf
    ]
    record = _record(turns)

    expected = {
        "turns": [
            {"index": 0, "move": "Flamethrower", "damage": 120, "crit": False, "miss": False, "faint": None},
            {"index": 1, "move": "Surf", "damage": 0, "crit": False, "miss": False, "faint": None},
        ],
    }

    report = score_against_ground_truth(record, expected)
    assert report.aggregate < 1.0
    assert report.move_match == 1
    assert report.move_total == 2


def test_empty_expected_no_division_by_zero() -> None:
    """Empty expected dict must return aggregate=0.0 without ZeroDivisionError."""
    record = _record([])
    report = score_against_ground_truth(record, {})
    assert report.aggregate == 0.0


def test_roster_scoring() -> None:
    """Roster overlap is counted correctly."""
    teams = [
        Team(
            label="player1",
            pokemon=[
                Pokemon(name="Pikachu", owner_team="player1"),
                Pokemon(name="Charizard", owner_team="player1"),
                Pokemon(name="Blastoise", owner_team="player1"),
            ],
        )
    ]
    record = _record([], teams=teams)

    expected = {
        "teams": [
            {"label": "player1", "pokemon": ["Pikachu", "Charizard", "Mewtwo"]},
        ],
        "turns": [],
    }

    report = score_against_ground_truth(record, expected)
    # 2 of 3 expected pokemon found
    assert report.roster_match == 2
    assert report.roster_total == 3


def test_score_report_is_named_tuple() -> None:
    """ScoreReport is a NamedTuple with the correct fields."""
    report = score_against_ground_truth(_record([]), {})
    assert isinstance(report, ScoreReport)
    assert hasattr(report, "aggregate")
    assert hasattr(report, "details")
    assert isinstance(report.details, list)
