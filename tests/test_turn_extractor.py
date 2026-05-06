"""Tests for pipeline.turn_extractor — Step 9."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pokemon_recorder.pipeline.battle_detector import BattleSegment
from pokemon_recorder.pipeline.ocr import OcrToken
from pokemon_recorder.pipeline.turn_extractor import (
    derive_winner,
    extract_team_rosters,
    extract_turns,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_token(text: str, conf: float = 0.9) -> OcrToken:
    return OcrToken(text=text, confidence=conf, bbox=(0, 0, 100, 20))


def _make_fake_ocr(tokens_by_call: list[list[OcrToken]]):
    """Return a fake OcrEngine whose recognize() returns tokens in order."""

    call_idx = [0]

    class _FakeEngine:
        def recognize(self, crop):
            idx = call_idx[0] % len(tokens_by_call)
            call_idx[0] += 1
            return tokens_by_call[idx]

        def recognize_batch(self, crops):
            return [self.recognize(c) for c in crops]

    return _FakeEngine()


def _fake_ingest_frames(frames: list[tuple[int, float, np.ndarray]]):
    """Return a callable that replaces ingest.iter_window."""
    def _iter_window(path, start_ts, end_ts, target_fps=None):
        for fi, ts, bgr in frames:
            if start_ts - 0.1 <= ts <= end_ts + 0.1:
                yield fi, ts, bgr

    return _iter_window


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_extract_turns_basic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """extract_turns returns ≥1 Turn with expected fields."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=60, team_preview_frames=[10])

    # Build synthetic BATTLE_TURN frames in [0.0, 1.75] s so the first
    # dense window (t_center=1.0, dense=[0.5,1.5]) covers the dense frames.
    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]

    # Dense frames for iter_window — inside dense window [0.5, 1.5]
    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dense_frames = [(25, 0.6, dense_bgr), (26, 0.9, dense_bgr), (27, 1.2, dense_bgr)]

    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    # Scripted OCR — 4 calls per dense frame (banner, hp_row p1, hp_row p2, result_banner).
    # Move (Flamethrower) and pokemon names repeat across all 3 dense frames so the
    # ≥2-frame minimum (v0.6.1) is satisfied for actor/move detection.
    per_frame_tokens = [
        [_make_token("Flamethrower", 0.9), _make_token("120", 0.88)],  # turn_banner
        [_make_token("Charizard", 0.9)],                                # hp_row p1
        [_make_token("Blastoise", 0.9)],                                # hp_row p2
        [],                                                             # result_banner
    ]
    long_sequence = per_frame_tokens * 20
    fake_ocr = _make_fake_ocr(long_sequence)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) >= 1, "Expected at least one turn"
    t = turns[0]
    assert t.index == 0
    assert t.frame_range[0] >= 20


def test_extract_turns_crit_from_dense_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """crit_flag=True must be detected even if crit text only appears in dense window."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=40, team_preview_frames=[])

    # Battle frames in [0.0, 1.75] s so first dense window [0.5, 1.5] is populated.
    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]

    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Dense window contains "Critical hit!" — this is the kill-test for B4.
    # Place dense frames inside the expected dense window [0.5, 1.5] s.
    dense_frames = [
        (21, 0.6, dense_bgr),
        (22, 0.8, dense_bgr),
        (23, 1.0, dense_bgr),
    ]

    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    # Tokens: move box returns "Critical hit!" on some calls
    tokens_sequence = [
        [_make_token("Critical hit!", 0.9)],   # move_box
        [_make_token("85", 0.85)],             # damage_overlay
        [_make_token("Pikachu", 0.9)],         # nameplate p1
        [_make_token("Eevee", 0.9)],           # nameplate p2
        [],                                    # result_banner
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 20)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) >= 1
    assert turns[0].crit_flag is True, "crit_flag should be True from dense window"


# ---------------------------------------------------------------------------
# derive_winner tests
# ---------------------------------------------------------------------------


def test_derive_winner_player1() -> None:
    assert derive_winner(["WINNER!", "you win"]) == "player1"


def test_derive_winner_player2() -> None:
    assert derive_winner(["DEFEAT"]) == "player2"


def test_derive_winner_none() -> None:
    assert derive_winner(["???"]) is None


def test_derive_winner_chinese_win() -> None:
    assert derive_winner(["胜利"]) == "player1"


def test_derive_winner_chinese_lose() -> None:
    assert derive_winner(["败北"]) == "player2"


# ---------------------------------------------------------------------------
# extract_team_rosters — v0.3 new signature
# ---------------------------------------------------------------------------


def test_extract_team_rosters_new_signature() -> None:
    """extract_team_rosters with new (battle_turn_frames, ocr) signature produces Teams."""
    # Build synthetic battle_turn frames — 4 frames, sampled every 1 (sample_every_n=1)
    frames = [
        (i, float(i), np.zeros((480, 852, 3), dtype=np.uint8))
        for i in range(4)
    ]

    # Scripted OCR: active/ally tokens for each crop call per frame
    # Per frame: 4 crop_hp_row calls (p1-active, p1-ally, p2-active, p2-ally)
    tokens_sequence = [
        [_make_token("美纳斯", 0.85)],   # p1 active
        [_make_token("班基拉斯", 0.82)],  # p1 ally
        [_make_token("沙奈朵", 0.83)],   # p2 active
        [_make_token("一家鼠", 0.80)],   # p2 ally
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 10)

    teams = extract_team_rosters(
        battle_turn_frames=iter(frames),
        ocr=fake_ocr,
        sample_every_n=1,
    )

    assert len(teams) == 2, f"Expected 2 teams, got {len(teams)}"

    p1 = next((t for t in teams if t.label == "player1"), None)
    p2 = next((t for t in teams if t.label == "player2"), None)
    assert p1 is not None
    assert p2 is not None
    assert len(p1.pokemon) >= 1
    assert len(p2.pokemon) >= 1


def test_extract_team_rosters_empty_frames() -> None:
    """Empty battle_turn_frames returns empty list."""
    teams = extract_team_rosters(battle_turn_frames=iter([]))
    assert teams == []


def test_extract_turns_weather_terrain_events(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Weather and terrain tokens in turn banner populate Turn.weather_events/terrain_events."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=60, team_preview_frames=[10])

    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]

    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dense_frames = [(25, 0.6, dense_bgr), (26, 0.9, dense_bgr), (27, 1.2, dense_bgr)]
    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    # Banner returns weather event + pokemon name + move; hp_rows return the pokemon.
    # v0.6.2: extract_turns also OCRs the move_panel (5th call per dense frame).
    tokens_sequence = [
        # turn_banner: weather event + pokemon + move
        [
            _make_token("沙尘暴正在咆哮！", 0.9),
            _make_token("沙奈朵", 0.95),
            _make_token("精神强念", 0.95),
        ],
        # hp_row p1 active
        [_make_token("沙奈朵", 0.95)],
        # hp_row p2 active
        [_make_token("班基拉斯", 0.90)],
        # result_banner
        [],
        # move_panel — empty (panel not visible during announcement banner)
        [],
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 20)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) >= 1
    t = turns[0]
    assert t.move == "精神强念", f"Expected 精神强念, got {t.move}"
    assert "沙尘暴正在咆哮！" in t.weather_events, f"weather_events: {t.weather_events}"
    assert t.actor_pokemon == "沙奈朵", f"actor_pokemon: {t.actor_pokemon}"


def test_extract_turns_single_frame_move_filtered_when_visible_in_panel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A single-frame move must be filtered when it is also visible in the panel."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=60, team_preview_frames=[])

    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]

    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Only ONE dense frame — the move 近身战 appears exactly once
    dense_frames = [(25, 0.75, dense_bgr)]
    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    tokens_sequence = [
        [_make_token("近身战", 0.9)],    # turn_banner: move name (single frame)
        [_make_token("沙奈朵", 0.9)],    # hp_row p1
        [_make_token("班基拉斯", 0.9)],  # hp_row p2
        [],                              # result_banner
        [_make_token("近身战", 0.9)],    # move_panel: same move, so filter it
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 20)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) == 0, (
        f"Panel-visible single-frame move must be filtered; got {len(turns)} turn(s)"
    )


def test_extract_turns_accepts_single_frame_move_when_panel_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A one-frame banner move is accepted when not visible in the move panel."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=60, team_preview_frames=[])

    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]

    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dense_frames = [(25, 0.75, dense_bgr)]
    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    tokens_sequence = [
        [_make_token("近身战", 0.9)],    # turn_banner: move name (single frame)
        [_make_token("沙奈朵", 0.9)],    # hp_row p1
        [_make_token("班基拉斯", 0.9)],  # hp_row p2
        [],                              # result_banner
        [],                              # move_panel: empty, so move remains eligible
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 20)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) == 1
    assert turns[0].move == "近身战"


def test_extract_team_rosters_v05_rejects_timer_and_hp_tokens() -> None:
    """v0.5: timer values and HP numbers must NOT end up in Team.pokemon.

    Scripted OCR returns a mix of real Pokemon names and noisy tokens
    (timer, hp_value, hp_percent, number).  Only the Pokemon-classified
    tokens should appear in the roster.
    """
    frames = [
        (i, float(i), np.zeros((480, 852, 3), dtype=np.uint8))
        for i in range(4)
    ]

    # Per frame: 4 crop calls (p1-active, p1-ally, p2-active, p2-ally).
    # Each crop returns a mix of a real name plus noise tokens.
    tokens_sequence = [
        # p1 active — real name + timer noise + hp noise
        [_make_token("美纳斯", 0.88), _make_token("06:54", 0.9), _make_token("175/175", 0.9)],
        # p1 ally — real name + percent noise
        [_make_token("班基拉斯", 0.85), _make_token("100%", 0.9)],
        # p2 active — real name + number noise
        [_make_token("沙奈朵", 0.83), _make_token("54", 0.9)],
        # p2 ally — real name + junk (好胜 is a 2-char fragment that won't fuzzy-match at 0.85)
        [_make_token("一家鼠", 0.80), _make_token("好胜", 0.9)],
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 10)

    teams = extract_team_rosters(
        battle_turn_frames=iter(frames),
        ocr=fake_ocr,
        sample_every_n=1,
    )

    assert len(teams) == 2

    p1 = next((t for t in teams if t.label == "player1"), None)
    p2 = next((t for t in teams if t.label == "player2"), None)
    assert p1 is not None
    assert p2 is not None

    p1_names = {p.name for p in p1.pokemon}
    p2_names = {p.name for p in p2.pokemon}

    # Real Pokemon names must appear
    assert "美纳斯" in p1_names or "班基拉斯" in p1_names, f"p1 names: {p1_names}"
    assert "沙奈朵" in p2_names or "一家鼠" in p2_names, f"p2 names: {p2_names}"

    # Noise tokens must NOT appear
    all_names = p1_names | p2_names
    assert "06:54" not in all_names, "timer token must not become a Pokemon"
    assert "175/175" not in all_names, "hp_value token must not become a Pokemon"
    assert "100%" not in all_names, "hp_percent token must not become a Pokemon"
    assert "54" not in all_names, "number token must not become a Pokemon"
    assert "好胜" not in all_names, "short junk token must not become a Pokemon"


def test_extract_team_rosters_rejects_low_confidence_pokemon_matches() -> None:
    """Low-confidence fuzzy Pokemon matches must not enter rosters."""
    frames = [
        (i, float(i), np.zeros((480, 852, 3), dtype=np.uint8))
        for i in range(2)
    ]

    tokens_sequence = [
        [_make_token("波波", 0.71)],
        [_make_token("铝钢桥龙", 0.99)],
        [_make_token("波加曼", 0.51)],
        [_make_token("袋兽", 0.99)],
    ]
    fake_ocr = _make_fake_ocr(tokens_sequence * 4)

    teams = extract_team_rosters(
        battle_turn_frames=iter(frames),
        ocr=fake_ocr,
        sample_every_n=1,
    )

    all_names = {pokemon.name for team in teams for pokemon in team.pokemon}
    assert "铝钢桥龙" in all_names
    assert "袋兽" in all_names
    assert "波波" not in all_names
    assert "波加曼" not in all_names


def test_extract_turns_populates_actor_target_with_fuzzy_pokemon_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Truncated OCR names (``班基拉`` → 班基拉斯, ``美纳`` → 美纳斯) must
    fuzzy-resolve into actor/target. Pins pokemon_threshold alignment with
    extract_team_rosters."""
    import pokemon_recorder.pipeline.ingest as ingest_mod

    segment = BattleSegment(start_frame=20, end_frame=60, team_preview_frames=[10])

    battle_frames = [
        (20 + i, float(i) * 0.25, np.zeros((1080, 1920, 3), dtype=np.uint8))
        for i in range(9)
    ]
    dense_bgr = np.zeros((1080, 1920, 3), dtype=np.uint8)
    dense_frames = [(25, 0.6, dense_bgr), (26, 0.9, dense_bgr), (27, 1.2, dense_bgr)]

    monkeypatch.setattr(ingest_mod, "iter_window", _fake_ingest_frames(dense_frames))

    # OCR returns truncated Pokemon names that fuzzy-match in [0.85, 0.94].
    # Pre-fix default threshold 0.95 ⇒ kind=noise; post-fix 0.85 ⇒ kind=pokemon
    # with canonical resolved.  Each dense frame triggers 5 OCR calls in fixed
    # order: turn_banner, hp_row p1, hp_row p2, result_banner, move_panel.
    # Cycle length 5 so every dense frame re-emits the same content.
    per_frame_tokens = [
        [_make_token("拍击", 0.9)],            # 0: banner — known move canonical
        [_make_token("班基拉", 0.9)],          # 1: hp_p1 — fuzzy → 班基拉斯 (0.857)
        [_make_token("美纳", 0.9)],            # 2: hp_p2 — fuzzy → 美纳斯 (0.900)
        [],                                    # 3: result_banner
        [],                                    # 4: move_panel — empty so 拍击 stays eligible
    ]
    fake_ocr = _make_fake_ocr(per_frame_tokens)

    turns = extract_turns(
        segment=segment,
        frame_iter=iter(battle_frames),
        video_path=tmp_path / "fake.mp4",
        fps=4.0,
        ocr=fake_ocr,
    )

    assert len(turns) >= 1, "expected at least one turn"
    t = turns[0]
    assert t.move == "拍击", f"move should be 拍击, got {t.move!r}"
    assert t.actor_pokemon == "班基拉斯", (
        f"actor must resolve via fuzzy match to canonical 班基拉斯, got {t.actor_pokemon!r}"
    )
    assert t.target_pokemon == "美纳斯", (
        f"target must resolve via fuzzy match to canonical 美纳斯, got {t.target_pokemon!r}"
    )
