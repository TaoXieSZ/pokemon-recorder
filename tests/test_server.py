"""Tests for pokemon_recorder.server — dashboard API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pokemon_recorder.server.app import create_app


@pytest.fixture()
def reports_dir(tmp_path: Path) -> Path:
    d = tmp_path / "reports"
    d.mkdir()

    sample = {
        "id": "sample-00000100",
        "video": {"path": "/tmp/sample.mp4", "fps": 30.0, "duration_seconds": 120.0,
                  "resolution": [852, 480]},
        "start_frame": 100,
        "end_frame": 500,
        "teams": [
            {
                "label": "player1",
                "pokemon": [
                    {"name": "美纳斯", "owner_team": "player1", "level": None,
                     "item": None, "ability": None, "moves": [],
                     "confidence": 0.95, "uncertain": False},
                ],
                "selected_indices": [0],
                "uncertain": False,
            }
        ],
        "turns": [
            {"index": 0, "game_turn": 1, "actor_pokemon": "美纳斯", "move": "沙暴",
             "target_pokemon": None, "damage": None, "crit_flag": False,
             "miss_flag": False, "faint_event": None,
             "narrative_events": [], "weather_events": ["沙尘暴"], "terrain_events": [],
             "mega_events": ["喷火龙进行了超级进化！"],
             "frame_range": [100, 110], "confidence": 0.9, "uncertain": False},
        ],
        "winner": "player1",
        "all_weather_events": ["沙尘暴"],
        "all_terrain_events": [],
        "all_mega_events": ["喷火龙进行了超级进化！"],
        "generated_at": "2026-04-27T00:00:00Z",
    }
    (d / "sample-00000100.json").write_text(json.dumps(sample, ensure_ascii=False))
    return d


@pytest.fixture()
def client(reports_dir: Path) -> TestClient:
    return TestClient(create_app(reports_dir=reports_dir))


def test_list_battles_returns_summary(client: TestClient, reports_dir: Path) -> None:
    res = client.get("/api/battles")
    assert res.status_code == 200
    body = res.json()
    assert body["reports_dir"] == str(reports_dir.resolve())
    assert len(body["battles"]) == 1
    b = body["battles"][0]
    assert b["id"] == "sample-00000100"
    assert b["turn_count"] == 1
    assert b["winner"] == "player1"
    assert b["teams"][0]["pokemon"] == ["美纳斯"]
    assert b["mega_events"] == ["喷火龙进行了超级进化！"]


def test_list_battles_empty_dir(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    client = TestClient(create_app(reports_dir=empty))
    body = client.get("/api/battles").json()
    assert body["battles"] == []


def test_list_battles_missing_dir(tmp_path: Path) -> None:
    # Directory doesn't exist — endpoint should return empty list, not 500.
    client = TestClient(create_app(reports_dir=tmp_path / "nonexistent"))
    body = client.get("/api/battles").json()
    assert body["battles"] == []


def test_get_battle_returns_full_report(client: TestClient) -> None:
    res = client.get("/api/battles/sample-00000100")
    assert res.status_code == 200
    body = res.json()
    assert body["id"] == "sample-00000100"
    assert body["turns"][0]["move"] == "沙暴"


def test_get_battle_404_for_missing(client: TestClient) -> None:
    res = client.get("/api/battles/sample-99999999")
    assert res.status_code == 404


def test_get_battle_rejects_path_traversal(client: TestClient) -> None:
    # Path-traversal attempts must not escape the reports dir.
    for evil in ("../etc/passwd", "../../secret", "foo/bar"):
        res = client.get(f"/api/battles/{evil}")
        assert res.status_code in (400, 404)


def test_get_battle_rejects_invalid_id_shape(client: TestClient) -> None:
    res = client.get("/api/battles/not-an-id")
    assert res.status_code == 400


def test_index_serves_html(client: TestClient) -> None:
    res = client.get("/")
    assert res.status_code == 200
    assert "pokemon-recorder dashboard" in res.text
