"""Tests for pokedex normalization.

These tests assume the PokéAPI seed JSON has been built via:
  python scripts/build_pokedex.py --workers 10

If the JSON files are absent the loader returns empty dicts and
normalize_* returns the raw text unchanged; tests that require the full
national dex are skipped in that case.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from pokemon_recorder.domain.pokedex import normalize_move, normalize_pokemon

_DATA_DIR = Path(__file__).parent.parent / "src" / "pokemon_recorder" / "domain" / "_data"
_POKEMON_JSON = _DATA_DIR / "pokemon_seed.json"
_MOVES_JSON = _DATA_DIR / "moves_seed.json"

_has_pokemon_data = _POKEMON_JSON.exists() and _POKEMON_JSON.stat().st_size > 100
_has_moves_data = _MOVES_JSON.exists() and _MOVES_JSON.stat().st_size > 100

# ---------------------------------------------------------------------------
# JSON-load smoke tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built — run build_pokedex.py")
def test_pokemon_seed_loads() -> None:
    import json
    data = json.loads(_POKEMON_JSON.read_text(encoding="utf-8"))
    assert data["_metadata"]["count"] >= 1000, "Expected >= 1000 Pokemon from PokéAPI"
    assert len(data["entries"]) >= 1000


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built — run build_pokedex.py")
def test_moves_seed_loads() -> None:
    import json
    data = json.loads(_MOVES_JSON.read_text(encoding="utf-8"))
    assert data["_metadata"]["count"] >= 900, "Expected >= 900 moves from PokéAPI"
    assert len(data["entries"]) >= 900


# ---------------------------------------------------------------------------
# Normalization: below-threshold behaviour (always safe, no seed needed)
# ---------------------------------------------------------------------------


def test_normalize_pokemon_below_threshold() -> None:
    raw = "xxxxxxxxxxxxxxxxxxx"
    name, score = normalize_pokemon(raw)
    assert name == raw
    assert score < 0.6


def test_normalize_move_below_threshold() -> None:
    raw = "qqqqqqqqqqqqqqqqqq"
    name, score = normalize_move(raw)
    assert name == raw
    assert score < 0.6


def test_normalize_pokemon_returns_tuple() -> None:
    result = normalize_pokemon("Charizard")
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_normalize_move_returns_tuple() -> None:
    result = normalize_move("Earthquake")
    assert isinstance(result, tuple)
    assert len(result) == 2


# ---------------------------------------------------------------------------
# Pokemon normalization — require full national dex
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_en_exact_resolves_to_cn() -> None:
    """English 'Milotic' → CN canonical '美纳斯'."""
    name, score = normalize_pokemon("Milotic")
    assert name == "美纳斯", f"Expected '美纳斯', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_en_lowercase_resolves_to_cn() -> None:
    """Lowercase 'milotic' also resolves to '美纳斯'."""
    name, score = normalize_pokemon("milotic")
    assert name == "美纳斯", f"Expected '美纳斯', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_cn_canonical_exact() -> None:
    """Chinese canonical '美纳斯' resolves to itself."""
    name, score = normalize_pokemon("美纳斯")
    assert name == "美纳斯", f"Expected '美纳斯', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_cn_fuzzy_typo() -> None:
    """One-character CJK typo '美纳丝' → '美纳斯'."""
    name, score = normalize_pokemon("美纳丝")
    assert name == "美纳斯", f"Expected '美纳斯', got {name!r}"
    assert score >= 0.6


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_pikachu_resolves_to_cn() -> None:
    """EN 'Pikachu' → CN canonical '皮卡丘'."""
    name, score = normalize_pokemon("Pikachu")
    assert name == "皮卡丘", f"Expected '皮卡丘', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_pikachu_accent() -> None:
    """'Pikachú' fuzzy-matches → CN canonical '皮卡丘'."""
    name, score = normalize_pokemon("Pikachú")
    assert name == "皮卡丘", f"Expected '皮卡丘', got {name!r}"
    assert score >= 0.7


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_gen9_maushold() -> None:
    """Gen 9 'Maushold' → CN canonical '一家鼠'."""
    name, score = normalize_pokemon("Maushold")
    assert name == "一家鼠", f"Expected '一家鼠', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_pokemon_data, reason="pokemon_seed.json not built")
def test_normalize_pokemon_japanese_alias() -> None:
    """Japanese alias 'ミロカロス' → CN canonical '美纳斯'."""
    name, score = normalize_pokemon("ミロカロス")
    assert name == "美纳斯", f"Expected '美纳斯', got {name!r}"
    assert score >= 0.9


# ---------------------------------------------------------------------------
# Move normalization — require full move seed
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built")
def test_normalize_move_exact_en_thunderbolt() -> None:
    """EN 'Thunderbolt' → CN canonical '十万伏特'."""
    name, score = normalize_move("Thunderbolt")
    assert name == "十万伏特", f"Expected '十万伏特', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built")
def test_normalize_move_fuzzy_typo() -> None:
    """Typo 'thuderbolt' fuzzy-matches → '十万伏特'."""
    name, score = normalize_move("thuderbolt")
    assert name == "十万伏特", f"Expected '十万伏特', got {name!r}"
    assert score >= 0.6


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built")
def test_normalize_move_cn_protect() -> None:
    """CN '守住' (Protect's zh-hans from PokéAPI) resolves to itself."""
    name, score = normalize_move("守住")
    assert name == "守住", f"Expected '守住', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built")
def test_normalize_move_en_protect_resolves_to_cn() -> None:
    """EN 'Protect' → CN canonical '守住' (PokéAPI zh-hans)."""
    name, score = normalize_move("Protect")
    assert name == "守住", f"Expected '守住', got {name!r}"
    assert score >= 0.9


@pytest.mark.skipif(not _has_moves_data, reason="moves_seed.json not built")
def test_normalize_move_earthquake() -> None:
    """EN 'Earthquake' → CN canonical '地震'."""
    name, score = normalize_move("Earthquake")
    assert name == "地震", f"Expected '地震', got {name!r}"
    assert score >= 0.9
