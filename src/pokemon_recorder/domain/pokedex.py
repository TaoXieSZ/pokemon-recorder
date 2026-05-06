"""Pokedex and move-name normalization using rapidfuzz fuzzy matching.

Seed data is loaded from pre-built JSON files in the _data/ subdirectory.
To regenerate the JSON from PokéAPI run:
  python scripts/build_pokedex.py --workers 10
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from rapidfuzz import process as fz_process

_DATA_DIR = Path(__file__).parent / "_data"
_THRESHOLD = 60.0  # rapidfuzz scores are 0–100; 60 → 0.6 after normalisation


# ---------------------------------------------------------------------------
# JSON loaders
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_pokemon_seed() -> dict[str, list[str]]:
    """Load the pokedex from _data/pokemon_seed.json.

    Returns a dict mapping canonical_zh → list[alias].
    Returns an empty dict if the file does not exist (graceful fallback).
    """
    path = _DATA_DIR / "pokemon_seed.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    seed: dict[str, list[str]] = {}
    for entry in data.get("entries", []):
        key: str = entry.get("canonical_zh") or entry["english"]
        seed[key] = entry.get("aliases", [])
    return seed


@lru_cache(maxsize=1)
def _load_moves_seed() -> dict[str, list[str]]:
    """Load the move list from _data/moves_seed.json.

    Returns a dict mapping canonical_zh → list[alias].
    Returns an empty dict if the file does not exist (graceful fallback).
    """
    path = _DATA_DIR / "moves_seed.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    seed: dict[str, list[str]] = {}
    for entry in data.get("entries", []):
        key: str = entry.get("canonical_zh") or entry["english"]
        seed[key] = entry.get("aliases", [])
    return seed


# ---------------------------------------------------------------------------
# Module-level seed dicts (back-compat for any code importing these directly)
# ---------------------------------------------------------------------------

_POKEMON_SEED: dict[str, list[str]] = _load_pokemon_seed()
_MOVE_SEED: dict[str, list[str]] = _load_moves_seed()


# ---------------------------------------------------------------------------
# Candidate maps: alias → canonical_name
# ---------------------------------------------------------------------------


def _build_candidates(seed: dict[str, list[str]]) -> dict[str, str]:
    candidates: dict[str, str] = {}
    for canonical, aliases in seed.items():
        candidates[canonical] = canonical
        for alias in aliases:
            candidates[alias] = canonical
    return candidates


_POKEMON_CANDIDATES: dict[str, str] = _build_candidates(_POKEMON_SEED)
_MOVE_CANDIDATES: dict[str, str] = _build_candidates(_MOVE_SEED)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize_pokemon(text: str) -> tuple[str, float]:
    """Return ``(canonical_name, similarity_score)`` for *text*.

    Uses ``rapidfuzz.process.extractOne`` against all aliases in the pokemon
    seed.  ``similarity_score`` is normalised to ``[0.0, 1.0]``.
    If the best match scores below 0.6, the original *text* is returned
    unchanged so the caller can mark the result as uncertain.

    The canonical name is the **Chinese in-game form** as printed in the
    Pokemon Champions UI.
    """
    if not _POKEMON_CANDIDATES:
        return text, 0.0
    result = fz_process.extractOne(text, _POKEMON_CANDIDATES.keys())
    if result is None:
        return text, 0.0
    best_alias, score, _ = result
    norm_score = score / 100.0
    if score < _THRESHOLD:
        return text, norm_score
    canonical = _POKEMON_CANDIDATES[best_alias]
    return canonical, norm_score


def normalize_move(text: str) -> tuple[str, float]:
    """Return ``(canonical_name, similarity_score)`` for *text*.

    Same shape and threshold as :func:`normalize_pokemon` but operates on the
    move seed.  Canonical name is the Chinese in-game form.
    """
    if not _MOVE_CANDIDATES:
        return text, 0.0
    result = fz_process.extractOne(text, _MOVE_CANDIDATES.keys())
    if result is None:
        return text, 0.0
    best_alias, score, _ = result
    norm_score = score / 100.0
    if score < _THRESHOLD:
        return text, norm_score
    canonical = _MOVE_CANDIDATES[best_alias]
    return canonical, norm_score
