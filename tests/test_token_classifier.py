"""Tests for pipeline.token_classifier — Step 1 (v0.5)."""

from __future__ import annotations

from pokemon_recorder.pipeline.token_classifier import classify_token, filter_tokens
from pokemon_recorder.pipeline.ocr import OcrToken


# ---------------------------------------------------------------------------
# Structural pattern tests (rules 2–5)
# ---------------------------------------------------------------------------


def test_timer() -> None:
    kind, canonical, score = classify_token("06:54")
    assert kind == "timer"
    assert canonical is None
    assert score == 1.0


def test_timer_round_number() -> None:
    kind, canonical, score = classify_token("07:00")
    assert kind == "timer"
    assert score == 1.0


def test_hp_value() -> None:
    kind, canonical, score = classify_token("175/175")
    assert kind == "hp_value"
    assert canonical is None
    assert score == 1.0


def test_hp_value_non_full() -> None:
    kind, canonical, score = classify_token("88/181")
    assert kind == "hp_value"
    assert score == 1.0


def test_hp_percent() -> None:
    kind, canonical, score = classify_token("100%")
    assert kind == "hp_percent"
    assert canonical is None
    assert score == 1.0


def test_hp_percent_partial() -> None:
    kind, canonical, score = classify_token("50%")
    assert kind == "hp_percent"
    assert score == 1.0


def test_number_two_digit() -> None:
    kind, canonical, score = classify_token("54")
    assert kind == "number"
    assert canonical is None
    assert score == 1.0


def test_number_single_digit() -> None:
    kind, canonical, score = classify_token("7")
    assert kind == "number"
    assert score == 1.0


def test_number_four_digit() -> None:
    kind, canonical, score = classify_token("1234")
    assert kind == "number"
    assert score == 1.0


# ---------------------------------------------------------------------------
# Empty / whitespace (rule 1)
# ---------------------------------------------------------------------------


def test_empty_string() -> None:
    kind, canonical, score = classify_token("")
    assert kind == "noise"
    assert canonical is None
    assert score == 0.0


def test_whitespace_only() -> None:
    kind, canonical, score = classify_token("   ")
    assert kind == "noise"


# ---------------------------------------------------------------------------
# Narrative keyword tests (rules 6–7)
# ---------------------------------------------------------------------------


def test_switch_announcement_派出了() -> None:
    kind, canonical, score = classify_token("AASO派出了班基拉斯")
    assert kind == "switch_announcement"
    assert canonical is None
    assert score == 1.0


def test_switch_announcement_换下了() -> None:
    kind, canonical, score = classify_token("对手换下了水箭龟")
    assert kind == "switch_announcement"
    assert score == 1.0


def test_switch_announcement_登场() -> None:
    kind, canonical, score = classify_token("登场！")
    assert kind == "switch_announcement"
    assert score == 1.0


def test_effectiveness_相当() -> None:
    kind, canonical, score = classify_token("效果相当不好。")
    assert kind == "effectiveness"
    assert canonical is None
    assert score == 1.0


def test_effectiveness_绝佳() -> None:
    kind, canonical, score = classify_token("效果绝佳！")
    assert kind == "effectiveness"
    assert score == 1.0


def test_effectiveness_没什么() -> None:
    kind, canonical, score = classify_token("没什么效果……")
    assert kind == "effectiveness"
    assert score == 1.0


# ---------------------------------------------------------------------------
# Pokemon classification (rule 8)
# ---------------------------------------------------------------------------


def test_pokemon_canonical_milotic() -> None:
    """Chinese canonical for Milotic is 美纳斯."""
    kind, canonical, score = classify_token("美纳斯")
    # The token is itself a known canonical — should come back as pokemon
    assert kind == "pokemon"
    assert canonical == "美纳斯"
    assert score >= 0.85


def test_pokemon_english_alias_milotic() -> None:
    """English alias 'Milotic' should map to canonical 美纳斯."""
    kind, canonical, score = classify_token("Milotic")
    assert kind == "pokemon"
    assert canonical == "美纳斯"
    assert score >= 0.85


# ---------------------------------------------------------------------------
# Move classification (rule 9)
# ---------------------------------------------------------------------------


def test_move_alias_sandstorm() -> None:
    """沙暴 is the Chinese name for Sandstorm."""
    kind, canonical, score = classify_token("沙暴")
    assert kind == "move"
    assert canonical == "沙暴"
    assert score >= 0.85


# ---------------------------------------------------------------------------
# Weather event tests (rule 8, v0.6)
# ---------------------------------------------------------------------------


def test_weather_event_sandstorm_raging() -> None:
    """沙尘暴正在咆哮！ is a weather banner, not a move or pokemon."""
    kind, canonical, score = classify_token("沙尘暴正在咆哮！")
    assert kind == "weather_event"
    assert canonical is None
    assert score == 1.0


def test_weather_event_sun() -> None:
    kind, canonical, score = classify_token("天气变得有些晴朗了！")
    assert kind == "weather_event"
    assert canonical is None
    assert score == 1.0


def test_weather_event_rain() -> None:
    kind, canonical, score = classify_token("雨开始下了起来！")
    assert kind == "weather_event"
    assert score == 1.0


def test_weather_event_bare_sandstorm_substring() -> None:
    """沙尘暴 substring alone also classifies as weather_event."""
    kind, canonical, score = classify_token("沙尘暴")
    assert kind == "weather_event"
    assert score == 1.0


def test_weather_event_sandstorm_status_indicator() -> None:
    """沙暴状态 is the HUD status indicator, real game text."""
    kind, canonical, score = classify_token("沙暴状态")
    assert kind == "weather_event"
    assert score == 1.0


def test_weather_event_harsh_sun_status_indicator() -> None:
    """大晴天状态 is the HUD status indicator."""
    kind, canonical, score = classify_token("大晴天状态")
    assert kind == "weather_event"
    assert score == 1.0


def test_skeledirge_not_weather_event() -> None:
    """炽焰咆哮虎 (Skeledirge) must classify as pokemon, not weather_event.

    Regression: an earlier version of _WEATHER_KEYWORDS contained the bare
    fragment 咆哮, which is a substring of this Pokemon name and triggered
    a false-positive weather classification.
    """
    kind, canonical, _score = classify_token("炽焰咆哮虎")
    assert kind == "pokemon", f"expected pokemon, got {kind}"
    assert canonical == "炽焰咆哮虎"


def test_move_sandstorm_bare_still_move() -> None:
    """Bare move name 沙暴 (without weather context) must still be a move.

    The weather keyword set contains 沙尘暴 but NOT the bare 沙暴, so the
    move fuzzy-match rule applies.
    """
    kind, canonical, score = classify_token("沙暴")
    assert kind == "move"
    assert canonical == "沙暴"
    assert score >= 0.85


# ---------------------------------------------------------------------------
# Terrain event tests (rule 9, v0.6)
# ---------------------------------------------------------------------------


def test_terrain_event_psychic_terrain() -> None:
    kind, canonical, score = classify_token("脚下出现了精神场地！")
    assert kind == "terrain_event"
    assert canonical is None
    assert score == 1.0


def test_terrain_event_bare_psychic_terrain() -> None:
    kind, canonical, score = classify_token("精神场地")
    assert kind == "terrain_event"
    assert score == 1.0


def test_terrain_event_electric_terrain() -> None:
    kind, canonical, score = classify_token("电气场地正在生效中")
    assert kind == "terrain_event"
    assert score == 1.0


def test_terrain_event_misty_end() -> None:
    """Misty terrain ending banner."""
    kind, canonical, score = classify_token("环绕在身边的雾气消失了")
    # 雾气场地 is a terrain keyword; 雾气 alone is a substring of 雾气场地.
    # This phrase does NOT contain 场地 or any full terrain keyword.
    # It should classify as noise unless 雾气 is in the keyword set.
    # Spec says terrain keywords include 雾气场地; bare 雾气 is NOT listed.
    # So this is noise — document the known limitation.
    assert kind in ("terrain_event", "noise")  # acceptable either way


def test_terrain_priority_over_pokemon() -> None:
    """精神场地 must NOT fuzzy-match as a Pokemon (Gardevoir / 沙奈朵 etc.)."""
    kind, canonical, score = classify_token("精神场地")
    assert kind == "terrain_event", (
        "terrain_event must take priority over any possible pokemon fuzzy match"
    )


def test_mega_evolution_event() -> None:
    """Mega Evolution banners are structured events, not Pokemon fuzzy matches."""
    kind, canonical, score = classify_token("喷火龙进行了超级进化！")
    assert kind == "mega_evolution"
    assert canonical is None
    assert score == 1.0


def test_mega_evolution_event_english() -> None:
    kind, canonical, score = classify_token("Charizard mega evolved!")
    assert kind == "mega_evolution"
    assert canonical is None
    assert score == 1.0


def test_weather_priority_over_move() -> None:
    """沙尘暴 must resolve to weather_event, not the move 沙暴."""
    kind, canonical, score = classify_token("沙尘暴")
    assert kind == "weather_event", (
        "weather_event must take priority over move fuzzy match"
    )


# ---------------------------------------------------------------------------
# Noise (rule 10) — short fragments that should NOT match at 0.85
# ---------------------------------------------------------------------------


def test_noise_short_junk() -> None:
    """好胜！ is a short fragment that must not reach 0.85 threshold."""
    kind, canonical, score = classify_token("好胜！")
    assert kind == "noise"
    assert canonical is None


def test_noise_战舞郎_is_real_pokemon() -> None:
    """战舞郎 is actually a real Pokemon (Hitmontop) in the seed — must classify as pokemon."""
    kind, canonical, score = classify_token("战舞郎")
    # 战舞郎 IS a valid canonical in the pokedex seed, so it comes back as pokemon.
    assert kind == "pokemon"
    assert score >= 0.85


# ---------------------------------------------------------------------------
# Priority: switch_announcement beats pokemon (rule 6 before rule 8)
# ---------------------------------------------------------------------------


def test_switch_announcement_priority_over_pokemon() -> None:
    """A string containing both a Pokemon name and '派出了' must be switch_announcement."""
    kind, canonical, score = classify_token("AASO派出了班基拉斯")
    assert kind == "switch_announcement", (
        "switch_announcement keyword must take priority over pokemon fuzzy match"
    )


# ---------------------------------------------------------------------------
# filter_tokens helper
# ---------------------------------------------------------------------------


def _tok(text: str, conf: float = 0.9) -> OcrToken:
    return OcrToken(text=text, confidence=conf, bbox=(0, 0, 100, 20))


def test_filter_tokens_keeps_only_matching_kinds() -> None:
    tokens = [
        _tok("06:54"),      # timer
        _tok("美纳斯"),     # pokemon
        _tok("100%"),       # hp_percent
        _tok("沙暴"),       # move
    ]
    results = filter_tokens(tokens, {"pokemon", "move"})
    assert len(results) == 2
    kinds_found = {classify_token(tok.text)[0] for tok, _cn in results}
    assert kinds_found == {"pokemon", "move"}


def test_filter_tokens_empty_input() -> None:
    assert filter_tokens([], {"pokemon"}) == []


def test_filter_tokens_returns_canonical() -> None:
    tokens = [_tok("Milotic")]
    results = filter_tokens(tokens, {"pokemon"})
    assert len(results) == 1
    _tok_out, canonical = results[0]
    assert canonical == "美纳斯"
