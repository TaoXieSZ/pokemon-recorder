"""Classify OCR tokens by semantic category before field assignment.

A single OCR call against an anchor region returns a list of OcrTokens —
some are Pokemon names, some are move names, some are timer/HP/narrative
text from overlapping UI elements.  This module assigns a category to each
token using regex + the pokedex/moves seed.

Trade-off: The Pokemon and Move pools are large (1025 + 937 entries).
Random short OCR fragments (e.g. 3-char strings like ``好胜``) can fuzzy-match
both pools at low scores.  The default threshold of 0.85 reduces false
positives at the cost of missing very noisy/partial OCR reads.  Callers that
need higher recall can lower the threshold; callers that need high precision
should keep it at 0.85 or raise it.

Keyword priority: structural patterns (timer, HP, percent, integer) are
checked before fuzzy matching so that ``06:54`` is never misclassified as a
Pokemon name even if some move name happens to fuzzy-match it at 0.85.
Similarly, narrative-keyword checks precede fuzzy matching so that
``AASO派出了班基拉斯`` is always ``switch_announcement``, not ``pokemon``.

v0.6 additions: weather_event and terrain_event kinds added (rules 8–9,
before pokemon/move fuzzy match).  This prevents weather banner phrases like
``沙尘暴正在咆哮！`` from fuzzy-matching the move ``沙暴``.
"""

from __future__ import annotations

import re
from typing import Literal

from pokemon_recorder.domain import pokedex
from pokemon_recorder.pipeline.ocr import OcrToken

__all__ = [
    "TokenKind",
    "classify_token",
    "filter_tokens",
]

TokenKind = Literal[
    "pokemon",
    "move",
    "number",
    "timer",
    "hp_value",
    "hp_percent",
    "switch_announcement",
    "effectiveness",
    "send_out_announcement",
    "weather_event",
    "terrain_event",
    "mega_evolution",
    "noise",
]

# Pre-compiled patterns for the structural checks (rules 2–5).
_RE_TIMER = re.compile(r"^\d+:\d+$")
_RE_HP_VALUE = re.compile(r"^\d+/\d+$")
_RE_HP_PERCENT = re.compile(r"^\d+%$")
_RE_NUMBER = re.compile(r"^\d{1,4}$")

# Narrative keyword fragments (Chinese in-game text).
_SWITCH_KEYWORDS = {"派出了", "换下了", "登场", "让出了场地"}
_EFFECTIVENESS_KEYWORDS = {"效果", "没什么效果", "效果绝佳", "效果相当"}

# Weather event keywords (Chinese in-game text, v0.6).
# These substrings appear in battle banner messages announcing weather state.
# Checked BEFORE pokemon/move fuzzy match to prevent phrases like
# "沙尘暴正在咆哮！" from matching the move 沙暴.
_WEATHER_KEYWORDS = {
    "沙尘暴",       # Sandstorm active / raging
    "沙暴状态",     # Sandstorm status (HUD indicator — real game text)
    "大晴天",       # Harsh sunlight (also matches 大晴天状态)
    "阳光强烈",     # Intense sunlight
    "烈日当空",     # Sun blazing down
    "暴雨",         # Heavy rain
    "下起了雨",     # It started raining
    "下雨状态",     # Rain status (HUD indicator)
    "雨开始",       # Rain began (e.g. 雨开始下了起来！)
    "雨依旧",       # Rain continues
    "冰雹",         # Hail (also matches 冰雹状态)
    "暴风雪",       # Blizzard (also matches 暴风雪状态)
    "雪在下",       # Snow is falling
    "持续中",       # "…is continuing"
    "天气",         # generic weather mention
    "阳光",         # sunlight (substring)
    "下雨",         # raining
    "下雪",         # snowing
}

# Terrain event keywords (Chinese in-game text, v0.6).
_TERRAIN_KEYWORDS = {
    "精神场地",     # Psychic Terrain
    "电气场地",     # Electric Terrain
    "雾气场地",     # Misty Terrain
    "迷雾场地",     # Misty Terrain (alt)
    "青草场地",     # Grassy Terrain
    "草地场地",     # Grassy Terrain (alt)
    "场地",         # generic terrain — covers all four ("脚下出现了精神场地！")
}

# Mega Evolution event keywords. Checked before pokemon/move fuzzy matching so
# event banners containing Pokemon names remain structured battle events.
_MEGA_EVOLUTION_KEYWORDS = {
    "超级进化",
    "mega evolution",
    "mega evolved",
    "mega-evolved",
    "mega进化",
}


def classify_token(
    text: str,
    *,
    pokemon_threshold: float = 0.95,
    move_threshold: float = 0.85,
) -> tuple[TokenKind, str | None, float]:
    """Return ``(kind, canonical_name_if_applicable, confidence_score)``.

    Rules are applied in priority order; first match wins.

    Parameters
    ----------
    text:
        Raw OCR token text.
    pokemon_threshold:
        Minimum fuzzy-match score (0–1) to accept a Pokemon classification.
    move_threshold:
        Minimum fuzzy-match score (0–1) to accept a move classification.
    """
    # Rule 1: empty / whitespace-only
    stripped = text.strip()
    if not stripped:
        return ("noise", None, 0.0)

    # Rule 2: timer  e.g. "06:54"
    if _RE_TIMER.match(stripped):
        return ("timer", None, 1.0)

    # Rule 3: HP value  e.g. "175/175"
    if _RE_HP_VALUE.match(stripped):
        return ("hp_value", None, 1.0)

    # Rule 4: HP percent  e.g. "100%"
    if _RE_HP_PERCENT.match(stripped):
        return ("hp_percent", None, 1.0)

    # Rule 5: pure integer (1–4 digits)  e.g. "175", "54"
    if _RE_NUMBER.match(stripped):
        return ("number", None, 1.0)

    # Rule 6: switch / send-out announcement keywords
    for kw in _SWITCH_KEYWORDS:
        if kw in stripped:
            return ("switch_announcement", None, 1.0)

    # Rule 7: effectiveness commentary
    for kw in _EFFECTIVENESS_KEYWORDS:
        if kw in stripped:
            return ("effectiveness", None, 1.0)

    # Rule 8: weather event (checked before pokemon/move fuzzy match).
    # Prevents banner phrases like "沙尘暴正在咆哮！" from matching move 沙暴.
    for kw in _WEATHER_KEYWORDS:
        if kw in stripped:
            return ("weather_event", None, 1.0)

    # Rule 9: terrain event (checked before pokemon/move fuzzy match).
    for kw in _TERRAIN_KEYWORDS:
        if kw in stripped:
            return ("terrain_event", None, 1.0)

    # Rule 10: Mega Evolution event (checked before pokemon/move fuzzy match).
    lowered = stripped.lower()
    for kw in _MEGA_EVOLUTION_KEYWORDS:
        if kw in stripped or kw in lowered:
            return ("mega_evolution", None, 1.0)

    # Rule 11: Pokemon fuzzy match
    canonical_pokemon, score_pokemon = pokedex.normalize_pokemon(stripped)
    # Accept if score >= threshold AND it is a genuine match (canonical differs
    # from input, OR it is an exact canonical entry with score 1.0).
    if score_pokemon >= pokemon_threshold and (
        canonical_pokemon != stripped or score_pokemon == 1.0
    ):
        # Verify it is actually a known canonical (exact hit always qualifies).
        if score_pokemon == 1.0 or canonical_pokemon != stripped:
            return ("pokemon", canonical_pokemon, score_pokemon)

    # Rule 12: Move fuzzy match
    canonical_move, score_move = pokedex.normalize_move(stripped)
    if score_move >= move_threshold and (
        canonical_move != stripped or score_move == 1.0
    ):
        if score_move == 1.0 or canonical_move != stripped:
            return ("move", canonical_move, score_move)

    # Rule 13: fallback
    return ("noise", None, 0.0)


def filter_tokens(
    tokens: list[OcrToken],
    kinds: set[TokenKind],
) -> list[tuple[OcrToken, str | None]]:
    """Return tokens whose classification falls in *kinds*.

    Each result is ``(token, canonical_name_or_None)``.
    """
    results: list[tuple[OcrToken, str | None]] = []
    for tok in tokens:
        kind, canonical, _score = classify_token(tok.text)
        if kind in kinds:
            results.append((tok, canonical))
    return results
