"""Turn extractor — converts a BattleSegment into structured Turn objects.

v0.5: Semantic token classification before field assignment.  Each OCR token
is first classified (pokemon / move / number / timer / hp_value / narrative /
noise) and then routed to the appropriate Turn field.  This prevents timer
values (``06:54``) and HP numbers (``175/175``) from bleeding into
``actor_pokemon`` or ``move`` fields.

v0.6 changes:
- Banner pokemon tokens (from turn_banner crop) are accumulated in a new
  ``pokemon_banner_frames`` pool and used to fill actor_pokemon when hp_row
  yields no match.  Actor/target assignment logic extracted to
  ``_assign_actor_target()``.
- 2-frame minimum dropped entirely for moves and pokemon — a single dense
  frame is sufficient given the 0.85 token-classifier threshold.
- weather_event / terrain_event tokens from banners are collected and
  populated into Turn.weather_events / Turn.terrain_events.
- mega_evolution tokens from banners are collected into Turn.mega_events.

MVP simplification: instead of move-panel transition detection, frames are
batched into fixed N-second windows (default 2.0 s), one Turn per window.
TODO: replace with move_panel_edge template-match transition detection when
calibrated anchors are available.

Single-threaded MVP — do not call from multiple threads.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from pokemon_recorder.domain.models import Pokemon, Team, Turn
from pokemon_recorder.pipeline import ingest
from pokemon_recorder.pipeline.battle_detector import BattleSegment
from pokemon_recorder.pipeline.ocr import (
    OcrEngine,
    OcrToken,
    crop_move_panel,
    crop_pokemon_name,
    crop_result_banner,
    crop_turn_banner,
    crop_weather_hud,
)
from pokemon_recorder.pipeline.token_classifier import TokenKind, classify_token

log = logging.getLogger(__name__)

__all__ = ["extract_turns", "extract_team_rosters", "derive_winner"]

_WINDOW_SECONDS = 2.0  # MVP turn-window duration
_DENSE_OCR_WINDOW_SECONDS = 1.0
_DENSE_OCR_MIN_FPS = 1.0

# Crit/miss keyword sets (English + Chinese)
_CRIT_KEYWORDS = {"critical", "crit", "会心", "暴击"}
_MISS_KEYWORDS = {"miss", "missed", "失误", "落空"}
_FAINT_KEYWORDS = {"fainted", "倒下", "濒死"}

# Winner/loser detection patterns — expanded for Chinese Pokemon Champions UI.
# NOTE: this keyword set may need expansion as more videos are processed.
_WIN_KEYWORDS_CN = {"胜利", "获胜", "赢了"}
_WIN_KEYWORDS_EN = {"win", "winner", "victory", "1st", "winner", "winning"}
_WIN_KEYWORDS = _WIN_KEYWORDS_CN | _WIN_KEYWORDS_EN

_LOSE_KEYWORDS_CN = {"败北", "失败", "输了"}
_LOSE_KEYWORDS_EN = {"lose", "loser", "defeat", "losing"}
_LOSE_KEYWORDS = _LOSE_KEYWORDS_CN | _LOSE_KEYWORDS_EN

# Narrative token kinds collected into Turn.narrative_events
_NARRATIVE_KINDS: set[TokenKind] = {
    "switch_announcement",
    "effectiveness",
    "send_out_announcement",
}

# Weather/terrain token kinds collected into Turn.weather_events / Turn.terrain_events
_WEATHER_KIND: TokenKind = "weather_event"
_TERRAIN_KIND: TokenKind = "terrain_event"
_MEGA_KIND: TokenKind = "mega_evolution"

# Damage range filter: only accept integers in [1, 999] as damage numbers
_DAMAGE_MIN = 1
_DAMAGE_MAX = 999

# Fuzzy-match threshold for Pokemon name classification. Must stay aligned
# between extract_turns and extract_team_rosters; the 0.95 default of
# classify_token rejected ~92% of in-battle name reads (truncated rec output).
_POKEMON_FUZZY_THRESHOLD = 0.85

# Fuzzy-match threshold for move name classification. Looser than Pokemon
# (0.85) because post-attack banner glyphs render at lower OCR confidence
# (0.78–0.84) — the stricter 0.85 default dropped real moves to "unknown"
# and capped move-fill at ~24% in smoke runs.
_MOVE_FUZZY_THRESHOLD = 0.80

# Minimum number of distinct sampled frames a name must appear in before it
# is admitted to a team roster.  At sample_every_n=30 with ~7 sample points
# per battle, requiring ≥2 hits dropped real switch-in names that only
# appeared in 1 sample (active slot at that moment).  Floor=1 trusts the
# fuzzy-match canonical to be authoritative.
_ROSTER_MIN_FRAMES = 1

# Roster extraction sees persistent HUD text, not transient banner text.  Use
# a token-confidence floor to reject low-confidence fuzzy matches such as
# 波波/波加曼 produced from OCR garbage in smoke #9, while keeping move/banner
# recall tuning separate.
_ROSTER_TOKEN_CONFIDENCE_FLOOR = 0.80


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _tokens_contain(tokens: list[OcrToken], keywords: set[str]) -> bool:
    for tok in tokens:
        lower = tok.text.lower()
        for kw in keywords:
            if kw.lower() in lower:
                return True
    return False


def _best_text(tokens: list[OcrToken]) -> tuple[str | None, float]:
    """Return the highest-confidence text token and its confidence."""
    if not tokens:
        return None, 0.0
    best = max(tokens, key=lambda t: t.confidence)
    return best.text, best.confidence


def _avg_confidence(token_lists: list[list[OcrToken]]) -> float:
    all_tokens = [t for lst in token_lists for t in lst]
    if not all_tokens:
        return 1.0
    return sum(t.confidence for t in all_tokens) / len(all_tokens)


# ---------------------------------------------------------------------------
# Actor/target assignment helper (v0.6)
# ---------------------------------------------------------------------------


def _assign_actor_target(
    pokemon_p1_frames: dict[str, set[int]],
    pokemon_p2_frames: dict[str, set[int]],
    pokemon_banner_frames: dict[str, set[int]],
    turn_index: int,
    actor_min_frames: int = 2,
) -> tuple[str | None, str | None]:
    """Return ``(actor_pokemon, target_pokemon)`` for a turn window.

    Priority:
    1. If a banner pokemon name also appears in p1 hp_row → actor=p1 pokemon.
    2. If a banner pokemon name also appears in p2 hp_row → actor=p2 pokemon.
    3. Fall back to the banner pool alone using turn-parity heuristic.
    4. Fall back to hp_row pools using turn-parity heuristic.

    Parameters
    ----------
    pokemon_p1_frames:
        Canonical names seen in player1 hp_row crops → set of frame indices.
    pokemon_p2_frames:
        Canonical names seen in player2 hp_row crops → set of frame indices.
    pokemon_banner_frames:
        Canonical names seen in turn_banner crops → set of frame indices.
    turn_index:
        0-based turn counter used for parity fallback.
    actor_min_frames:
        Minimum dense frames required before a Pokemon name can drive
        actor/target assignment.
    """

    def _pick(frames_dict: dict[str, set[int]]) -> str | None:
        if not frames_dict:
            return None
        eligible = {k: v for k, v in frames_dict.items() if len(v) >= actor_min_frames}
        if not eligible:
            return None
        return max(eligible, key=lambda k: len(eligible[k]))

    # Attempt banner-corroborated assignment
    if pokemon_banner_frames:
        banner_name = _pick(pokemon_banner_frames)
        if banner_name is not None:
            if banner_name in pokemon_p1_frames:
                # Banner + p1 hp_row agree → actor is player1's pokemon
                actor = banner_name
                target = _pick(pokemon_p2_frames)
                return actor, target
            if banner_name in pokemon_p2_frames:
                # Banner + p2 hp_row agree → actor is player2's pokemon
                actor = banner_name
                target = _pick(pokemon_p1_frames)
                return actor, target
            # Banner name alone (no hp_row corroboration) — use parity
            if turn_index % 2 == 0:
                # Even turns: actor=p1, but banner overrides if p1 hp_row empty
                actor = _pick(pokemon_p1_frames) or banner_name
                target = _pick(pokemon_p2_frames)
            else:
                actor = _pick(pokemon_p2_frames) or banner_name
                target = _pick(pokemon_p1_frames)
            return actor, target

    # No banner pokemon — fall back to hp_row parity assignment
    if turn_index % 2 == 0:
        actor = _pick(pokemon_p1_frames)
        target = _pick(pokemon_p2_frames)
    else:
        actor = _pick(pokemon_p2_frames)
        target = _pick(pokemon_p1_frames)
    return actor, target


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _attribute(effects: set[str], actors: set[str]) -> set[str]:
    """Compose ``actor→effect`` pairs from a weather_hud dense window.

    No actors means we return the bare effect strings unchanged so the
    consumer still sees the state change; missing effects yields an empty
    set regardless of actor presence.
    """
    if not effects:
        return set()
    if not actors:
        return effects
    return {f"{a}→{e}" for a in actors for e in effects}


def _drop_attributed_duplicates(base: set[str], attributed: set[str]) -> set[str]:
    """Drop bare effects already covered by an ``actor→effect`` form.

    Trailing punctuation is normalized so half-width / full-width OCR
    variants (e.g. ``开始下雨了!`` vs ``开始下雨了！``) collapse to the
    attributed canonical.
    """
    if not attributed:
        return base

    def _norm(s: str) -> str:
        return s.rstrip("！!。.")

    norm_attr = {_norm(a) for a in attributed}
    return {b for b in base if not any(a.endswith(f"→{_norm(b)}") for a in norm_attr)}


def _drop_prefix_duplicates(items: set[str]) -> set[str]:
    """Drop strings that are a strict prefix of another item in the same set.

    OCR on transient banners often produces frame-by-frame growth variants
    (e.g. ``"对手的狠辣椒超级进化成"`` followed one frame later by
    ``"对手的狠辣椒超级进化成了"``).  Both classify as the same event kind,
    but the shorter is just an earlier read of the longer.  Keep the longest
    surviving string per same-prefix family.
    """
    if len(items) < 2:
        return items
    sorted_items = sorted(items, key=len, reverse=True)
    kept: list[str] = []
    for s in sorted_items:
        if any(longer.startswith(s) and longer != s for longer in kept):
            continue
        kept.append(s)
    return set(kept)


def _dump_debug_crops(
    debug_dir: Path,
    frame_index: int,
    frame_ts: float,
    crops_by_kind: dict[str, "np.ndarray"],  # type: ignore[name-defined]
    ocr_payload: dict,
) -> None:
    """Write per-frame OCR crops + a JSON sidecar to *debug_dir*.

    Filenames use ``<frame_index>-<ts_ms>-<kind>.png`` so a directory listing
    is sortable by frame and human-readable.  OCR tokens + classifications go
    into a sibling ``<frame_index>-<ts_ms>-ocr.json``.
    """
    try:
        import cv2
    except ImportError:
        log.warning("cv2 unavailable; skipping debug-crop dump.")
        return
    debug_dir.mkdir(parents=True, exist_ok=True)
    ts_ms = int(round(frame_ts * 1000))
    stem = f"{frame_index:08d}-{ts_ms:09d}"
    for kind, crop in crops_by_kind.items():
        if crop is None or crop.size == 0:
            continue
        path = debug_dir / f"{stem}-{kind}.png"
        try:
            cv2.imwrite(str(path), crop)
        except Exception as exc:
            log.warning("Failed to write debug crop %s: %s", path, exc)
    json_path = debug_dir / f"{stem}-ocr.json"
    try:
        json_path.write_text(
            json.dumps(ocr_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as exc:
        log.warning("Failed to write debug OCR json %s: %s", json_path, exc)


def _extract_turn_from_dense_frames(
    *,
    turn_index: int,
    window_frames: list[tuple[int, float]],
    dense_frames: list[tuple[int, float, "np.ndarray"]],  # type: ignore[name-defined]
    ocr_engine: OcrEngine,
    actor_min_frames: int = 2,
    debug_dir: Path | None = None,
) -> Turn | None:
    """OCR one logical turn window from already-decoded dense frames."""
    # Per-frame token accumulation — classified into buckets
    # banner_tokens: all tokens from turn_banner (move + damage source)
    # name_p1/p2_tokens: tokens from hp_row crops (Pokemon name source)
    # flag_tokens: all tokens for keyword-based flag detection
    banner_tokens_all: list[OcrToken] = []
    name_p1_tokens_all: list[OcrToken] = []
    name_p2_tokens_all: list[OcrToken] = []

    # Per-frame presence counts — no 2-frame minimum (v0.6: dropped).
    # {canonical_name: set of frame indices where it appeared}
    pokemon_p1_frames: dict[str, set[int]] = {}
    pokemon_p2_frames: dict[str, set[int]] = {}
    pokemon_banner_frames: dict[str, set[int]] = {}  # v0.6: banner pokemon pool
    move_frames: dict[str, set[int]] = {}
    damage_frames: dict[int, set[int]] = {}

    crit_flag = False
    miss_flag = False
    faint_flag = False
    narrative_set: set[str] = set()
    weather_set: set[str] = set()   # v0.6
    terrain_set: set[str] = set()   # v0.6
    mega_set: set[str] = set()
    # v0.7: weather_hud-only buckets feed actor attribution.  Effects sourced
    # from turn_banner / result_banner already include the actor in the
    # OCR'd string (e.g. "对手的狠辣椒超级进化成了"), so they go straight to
    # the base sets.  Only the weather_hud crop produces split chip+banner
    # text ("大嘴鸥的" + "降雨" + "开始下雨了！") that needs joining.
    weather_hud_effects: set[str] = set()
    terrain_hud_effects: set[str] = set()
    mega_hud_effects: set[str] = set()
    weather_hud_actors: set[str] = set()
    # v0.6.2: moves visible in the move-selection panel (subtract from
    # banner-detected moves to suppress geometry-overlap noise).
    panel_moves: set[str] = set()

    frame_seq = 0
    for _fi, _ts, bgr in dense_frames:
        crop_banner = crop_turn_banner(bgr)
        crop_p1 = crop_pokemon_name(bgr, "player1", "active")
        crop_p2 = crop_pokemon_name(bgr, "player2", "active")
        crop_result = crop_result_banner(bgr)
        crop_panel = crop_move_panel(bgr)
        crop_weather = crop_weather_hud(bgr)

        frame_banner = ocr_engine.recognize(crop_banner, kind="turn_banner")
        # Use the name-only sub-anchor (when authored) instead of the
        # full hp_row.  hp_row OCR also captures timer/HP/ability text
        # which confuses the rec model on similar-shape characters
        # (e.g. 啤 vs 咆 in 炽焰咆哮虎).  Falls back to leftmost 40%
        # of hp_row when the name anchor is not authored.
        frame_p1 = ocr_engine.recognize(crop_p1, kind="pokemon_name")
        frame_p2 = ocr_engine.recognize(crop_p2, kind="pokemon_name")
        frame_result = ocr_engine.recognize(crop_result, kind="result_banner")
        # v0.6.2: separate OCR pass on move panel so panel-visible
        # moves can be subtracted from banner-detected moves below.
        frame_panel = ocr_engine.recognize(crop_panel, kind="move_panel")
        # weather_hud anchor (added 2026-05-08) covers the transient overlay
        # rendered when weather/terrain/mega state CHANGES — captures both the
        # attribution chip ("大嘴鸥的/降雨") and announcement banner
        # ("开始下雨了！").  No-op text most frames; populates on transitions.
        frame_weather = ocr_engine.recognize(crop_weather, kind="weather_hud")

        if debug_dir is not None:
            payload_tokens: dict[str, list[dict]] = {}
            for kind_name, toks in (
                ("turn_banner", frame_banner),
                ("pokemon_name_player1_active", frame_p1),
                ("pokemon_name_player2_active", frame_p2),
                ("result_banner", frame_result),
                ("move_panel", frame_panel),
                ("weather_hud", frame_weather),
            ):
                token_dicts: list[dict] = []
                for tok in toks:
                    kind, canonical, score = classify_token(
                        tok.text,
                        pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                        move_threshold=_MOVE_FUZZY_THRESHOLD,
                    )
                    token_dicts.append({
                        "text": tok.text,
                        "confidence": tok.confidence,
                        "bbox": list(tok.bbox),
                        "classified_kind": kind,
                        "canonical": canonical,
                        "score": score,
                    })
                payload_tokens[kind_name] = token_dicts
            _dump_debug_crops(
                debug_dir,
                frame_index=_fi,
                frame_ts=_ts,
                crops_by_kind={
                    "turn_banner": crop_banner,
                    "pokemon_name_player1_active": crop_p1,
                    "pokemon_name_player2_active": crop_p2,
                    "result_banner": crop_result,
                    "move_panel": crop_panel,
                    "weather_hud": crop_weather,
                },
                ocr_payload={
                    "turn_index": turn_index,
                    "frame_index": _fi,
                    "frame_ts": _ts,
                    "tokens": payload_tokens,
                },
            )
        for tok in frame_panel:
            kind, canonical, _score = classify_token(
                tok.text,
                pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                move_threshold=_MOVE_FUZZY_THRESHOLD,
            )
            if kind == "move" and canonical:
                panel_moves.add(canonical)
            elif kind == _MEGA_KIND:
                # Pokemon Champions renders the "超级进化" toggle inside the
                # move-selection panel rather than as a turn-banner flash.
                # Without this, mega activation is OCR'd cleanly but never
                # routed to Turn.mega_events.
                mega_set.add(tok.text.strip())

        banner_tokens_all.extend(frame_banner)
        name_p1_tokens_all.extend(frame_p1)
        name_p2_tokens_all.extend(frame_p2)

        # --- Classify and route banner tokens ---
        for tok in frame_banner:
            kind, canonical, _score = classify_token(
                tok.text,
                pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                move_threshold=_MOVE_FUZZY_THRESHOLD,
            )
            if kind == "move" and canonical:
                move_frames.setdefault(canonical, set()).add(frame_seq)
            elif kind == "pokemon" and canonical:
                # v0.6: banner pokemon pool — side determined later
                pokemon_banner_frames.setdefault(canonical, set()).add(frame_seq)
            elif kind == "number":
                val = int(tok.text.strip())
                if _DAMAGE_MIN <= val <= _DAMAGE_MAX:
                    damage_frames.setdefault(val, set()).add(frame_seq)
            elif kind in _NARRATIVE_KINDS:
                narrative_set.add(tok.text.strip())
            elif kind == _WEATHER_KIND:
                weather_set.add(tok.text.strip())
            elif kind == _TERRAIN_KIND:
                terrain_set.add(tok.text.strip())
            elif kind == _MEGA_KIND:
                mega_set.add(tok.text.strip())

        # --- Classify and route hp_row tokens ---
        for tok in frame_p1:
            kind, canonical, _score = classify_token(tok.text, pokemon_threshold=_POKEMON_FUZZY_THRESHOLD)
            if kind == "pokemon" and canonical:
                pokemon_p1_frames.setdefault(canonical, set()).add(frame_seq)
            elif kind in _NARRATIVE_KINDS:
                narrative_set.add(tok.text.strip())

        for tok in frame_p2:
            kind, canonical, _score = classify_token(tok.text, pokemon_threshold=_POKEMON_FUZZY_THRESHOLD)
            if kind == "pokemon" and canonical:
                pokemon_p2_frames.setdefault(canonical, set()).add(frame_seq)
            elif kind in _NARRATIVE_KINDS:
                narrative_set.add(tok.text.strip())

        # --- Route weather_hud overlay tokens (transition-only region) ---
        # The chip stores attribution text like "大嘴鸥的 / 降雨"; the lower
        # banner stores "开始下雨了！".  Both should be preserved verbatim so
        # the consumer can trace WHO caused the change to WHAT — the user
        # explicitly asked us NOT to surface the persistent turn-counter HUD
        # state ("下雨状态 5/5"), only the change events.
        for tok in frame_weather:
            text = tok.text.strip()
            kind, _canonical, _score = classify_token(
                text,
                pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                move_threshold=_MOVE_FUZZY_THRESHOLD,
            )
            if kind == _WEATHER_KIND:
                weather_hud_effects.add(text)
            elif kind == _TERRAIN_KIND:
                terrain_hud_effects.add(text)
            elif kind == _MEGA_KIND:
                mega_hud_effects.add(text)
            elif text.endswith("的") and len(text) > 1:
                # Possessive pattern "<actor>的" — strip the particle and
                # try a pokemon fuzzy-match to recover WHO triggered the
                # event.  classify_token returns "noise" for the raw
                # "大嘴鸥的" because the pokedex entry is "大嘴鸥".
                stripped = text[:-1]
                sub_kind, sub_canon, _ = classify_token(
                    stripped,
                    pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                )
                if sub_kind == "pokemon" and sub_canon:
                    weather_hud_actors.add(sub_canon)

        # --- Collect narratives + weather/terrain from result banner ---
        # The result_banner crop covers the mid-screen info panel where
        # HUD weather/terrain status indicators (沙暴状态, 大晴天状态,
        # 精神场地, etc.) actually render — turn_banner alone misses these.
        for tok in frame_result:
            kind, _canonical, _score = classify_token(tok.text, pokemon_threshold=_POKEMON_FUZZY_THRESHOLD)
            if kind in _NARRATIVE_KINDS:
                narrative_set.add(tok.text.strip())
            elif kind == _WEATHER_KIND:
                weather_set.add(tok.text.strip())
            elif kind == _TERRAIN_KIND:
                terrain_set.add(tok.text.strip())
            elif kind == _MEGA_KIND:
                mega_set.add(tok.text.strip())

        # --- Flag detection (uses ALL raw tokens, no classification filter) ---
        frame_flag_toks = frame_banner + frame_result
        crit_flag = crit_flag or _tokens_contain(frame_flag_toks, _CRIT_KEYWORDS)
        miss_flag = miss_flag or _tokens_contain(frame_flag_toks, _MISS_KEYWORDS)
        faint_flag = faint_flag or _tokens_contain(
            frame_result + frame_p1 + frame_p2, _FAINT_KEYWORDS
        )

        frame_seq += 1

    # --- Merge weather_hud-sourced events with actor attribution ---
    # If we observed BOTH a "<actor>的" chip AND an effect announcement in
    # the same dense window, attribute by emitting "actor→effect" entries.
    # If actors were not recovered, the bare effect is still surfaced so the
    # consumer at least sees the state change.  Multi-actor windows emit one
    # entry per actor; this is rare in practice (one trigger per state).
    weather_attributed = _attribute(weather_hud_effects, weather_hud_actors)
    terrain_attributed = _attribute(terrain_hud_effects, weather_hud_actors)
    mega_attributed = _attribute(mega_hud_effects, weather_hud_actors)
    weather_set = _drop_attributed_duplicates(weather_set, weather_attributed) | weather_attributed
    terrain_set = _drop_attributed_duplicates(terrain_set, terrain_attributed) | terrain_attributed
    mega_set = _drop_attributed_duplicates(mega_set, mega_attributed) | mega_attributed
    # H: collapse same-banner OCR growth variants ("...超级进化成"/"...超级进化成了").
    weather_set = _drop_prefix_duplicates(weather_set)
    terrain_set = _drop_prefix_duplicates(terrain_set)
    mega_set = _drop_prefix_duplicates(mega_set)

    # --- Aggregate ---
    # Move: most frequent canonical, requires ≥1 dense-frame appearance
    # AND not present in the move-selection panel within this window
    # (panel-filter rejects moves leaked from move_panel_edge geometry
    # overlap; 1-frame floor accommodates 2 fps sampling where ~0.5 s
    # banners often land in only one sample).
    move_name: str | None = None
    if move_frames:
        eligible_moves = {
            k: v for k, v in move_frames.items()
            if len(v) >= 1 and k not in panel_moves
        }
        if eligible_moves:
            move_name = max(eligible_moves, key=lambda k: len(eligible_moves[k]))

    # Damage: most frequent value in range
    damage: int | None = None
    if damage_frames:
        damage = max(damage_frames, key=lambda k: len(damage_frames[k]))

    # Actor/target: v0.6 banner-corroborated assignment
    actor_name, target_name = _assign_actor_target(
        pokemon_p1_frames,
        pokemon_p2_frames,
        pokemon_banner_frames,
        turn_index,
        actor_min_frames=actor_min_frames,
    )

    # Faint detection
    faint_event: str | None = None
    if faint_flag:
        best_name, _ = _best_text(name_p1_tokens_all + name_p2_tokens_all)
        faint_event = best_name

    # Skip windows where ALL classified slots are empty (pure-noise windows).
    # Windows with crit/miss/faint flags are never skipped even if other fields
    # are empty — the flags themselves are meaningful battle events.
    all_empty = (
        actor_name is None
        and target_name is None
        and move_name is None
        and damage is None
        and not narrative_set
        and not weather_set
        and not terrain_set
        and not mega_set
        and not crit_flag
        and not miss_flag
        and not faint_flag
    )
    if all_empty:
        return None

    # Confidence
    all_token_lists = [banner_tokens_all, name_p1_tokens_all, name_p2_tokens_all]
    conf = _avg_confidence(all_token_lists)
    if move_name is None or damage is None:
        conf *= 0.7

    frame_start = window_frames[0][0]
    frame_end = window_frames[-1][0]

    return Turn(
        index=turn_index,
        actor_pokemon=actor_name,
        move=move_name,
        target_pokemon=target_name,
        damage=damage,
        crit_flag=crit_flag,
        miss_flag=miss_flag,
        faint_event=faint_event,
        narrative_events=sorted(narrative_set),
        weather_events=sorted(weather_set),
        terrain_events=sorted(terrain_set),
        mega_events=sorted(mega_set),
        frame_range=(frame_start, frame_end),
        confidence=conf,
        uncertain=conf < 0.7,
    )


def _scan_prebattle_events(
    video_path: Path | str,
    start_ts: float,
    end_ts: float,
    dense_ocr_fps: float,
    ocr_engine: OcrEngine,
) -> tuple[set[str], set[str], set[str]]:
    """OCR ``weather_hud`` crops in the pre-segment window for trigger events.

    Pokemon Champions fires the player-cast weather banner ("开始下雨了！"
    + actor chip "<X>的") at battle start, which often falls a few frames
    before the first BATTLE_TURN-classified frame.  Without this scan, the
    triggering event is dropped from the BattleRecord because the main
    extraction window starts at ``segment.start_frame``.

    Returns ``(weather, terrain, mega)`` event sets — already attributed
    when actors were recovered, so they merge cleanly into ``turns[0]``.
    """
    if start_ts >= end_ts:
        return set(), set(), set()

    weather_hud_effects: set[str] = set()
    terrain_hud_effects: set[str] = set()
    mega_hud_effects: set[str] = set()
    actors: set[str] = set()

    for _fi, _ts, bgr in ingest.iter_window(
        video_path, start_ts, end_ts, target_fps=dense_ocr_fps
    ):
        tokens = ocr_engine.recognize(crop_weather_hud(bgr), kind="weather_hud")
        for tok in tokens:
            text = tok.text.strip()
            kind, _canonical, _score = classify_token(
                text,
                pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                move_threshold=_MOVE_FUZZY_THRESHOLD,
            )
            if kind == _WEATHER_KIND:
                weather_hud_effects.add(text)
            elif kind == _TERRAIN_KIND:
                terrain_hud_effects.add(text)
            elif kind == _MEGA_KIND:
                mega_hud_effects.add(text)
            elif text.endswith("的") and len(text) > 1:
                stripped = text[:-1]
                sub_kind, sub_canon, _ = classify_token(
                    stripped,
                    pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
                )
                if sub_kind == "pokemon" and sub_canon:
                    actors.add(sub_canon)

    return (
        _attribute(weather_hud_effects, actors),
        _attribute(terrain_hud_effects, actors),
        _attribute(mega_hud_effects, actors),
    )


def extract_turns(
    segment: BattleSegment,
    frame_iter: Iterable[tuple[int, float, "np.ndarray"]],  # type: ignore[name-defined]
    video_path: Path | str,
    fps: float,
    ocr: OcrEngine | None = None,
    dense_ocr_fps: float = 4.0,
    debug_crops_dir: Path | str | None = None,
    prebattle_lookback_seconds: float = 30.0,
) -> list[Turn]:
    """Extract :class:`Turn` objects from *segment*.

    *frame_iter* should yield ``(frame_index, timestamp_seconds, bgr_ndarray)``
    tuples pre-filtered to frames inside this segment that are classified as
    BATTLE_TURN.

    For each 2-second window of BATTLE_TURN frames:
      1. Dense sub-window decoded for overlay recovery (crit/miss).
      2. All OCR tokens classified by semantic category.
      3. Classified tokens routed to Turn fields — timer/HP noise is discarded.
    """
    if dense_ocr_fps < _DENSE_OCR_MIN_FPS:
        raise ValueError("dense_ocr_fps must be at least 1.0")

    ocr_engine = ocr or OcrEngine()

    # Collect all BATTLE_TURN frames for this segment
    battle_frames: list[tuple[int, float]] = []
    for fi, ts, _bgr in frame_iter:
        if segment.start_frame <= fi <= segment.end_frame:
            battle_frames.append((fi, ts))

    if not battle_frames:
        return []

    # Partition into fixed-size time windows
    first_ts = battle_frames[0][1]
    last_ts = battle_frames[-1][1]

    turn_specs: list[tuple[list[tuple[int, float]], float, float]] = []
    t_start = first_ts

    while t_start <= last_ts:
        t_end = t_start + _WINDOW_SECONDS
        window_frames = [(fi, ts) for fi, ts in battle_frames if t_start <= ts < t_end]

        if window_frames:
            t_center = (t_start + t_end) / 2.0
            dense_start = max(0.0, t_center - (_DENSE_OCR_WINDOW_SECONDS / 2.0))
            dense_end = t_center + (_DENSE_OCR_WINDOW_SECONDS / 2.0)
            turn_specs.append((window_frames, dense_start, dense_end))

        t_start = t_end

    if not turn_specs:
        return []

    global_dense_start = min(spec[1] for spec in turn_specs)
    global_dense_end = max(spec[2] for spec in turn_specs)
    dense_iter = iter(
        ingest.iter_window(
            video_path,
            global_dense_start,
            global_dense_end,
            target_fps=dense_ocr_fps,
        )
    )
    pending = next(dense_iter, None)
    turns: list[Turn] = []
    # Default/high-rate OCR keeps the existing two-frame actor corroboration.
    # Speed modes below 2 FPS can legitimately yield one sample in a 1-second
    # dense window, so they must accept one-frame name evidence.
    actor_min_frames = 2 if dense_ocr_fps >= 2.0 else 1

    debug_root: Path | None = Path(debug_crops_dir) if debug_crops_dir else None

    for window_frames, dense_start, dense_end in turn_specs:
        while pending is not None and pending[1] < dense_start:
            pending = next(dense_iter, None)

        dense_frames: list[tuple[int, float, "np.ndarray"]] = []  # type: ignore[name-defined]
        while pending is not None and pending[1] <= dense_end:
            dense_frames.append(pending)
            pending = next(dense_iter, None)

        turn_idx = len(turns)
        turn_debug_dir: Path | None = (
            debug_root / f"turn_{turn_idx:04d}" if debug_root is not None else None
        )
        turn = _extract_turn_from_dense_frames(
            turn_index=turn_idx,
            window_frames=window_frames,
            dense_frames=dense_frames,
            ocr_engine=ocr_engine,
            actor_min_frames=actor_min_frames,
            debug_dir=turn_debug_dir,
        )
        if turn is not None:
            turns.append(turn)

    # F: pre-segment trigger scan.  Extends the ingest window backward by
    # `prebattle_lookback_seconds` to recover weather / terrain / mega
    # transitions that fire just before the first BATTLE_TURN frame is
    # classified (e.g. drizzle on lead switch-in).  Recovered events merge
    # into turns[0] so the BattleRecord aggregate sees them.
    if turns and prebattle_lookback_seconds > 0:
        prebattle_end_ts = first_ts
        prebattle_start_ts = max(0.0, first_ts - prebattle_lookback_seconds)
        pre_weather, pre_terrain, pre_mega = _scan_prebattle_events(
            video_path,
            prebattle_start_ts,
            prebattle_end_ts,
            dense_ocr_fps,
            ocr_engine,
        )
        if pre_weather or pre_terrain or pre_mega:
            t0 = turns[0]
            merged_weather = sorted(set(t0.weather_events) | pre_weather)
            merged_terrain = sorted(set(t0.terrain_events) | pre_terrain)
            merged_mega = sorted(set(t0.mega_events) | pre_mega)
            turns[0] = t0.model_copy(
                update={
                    "weather_events": merged_weather,
                    "terrain_events": merged_terrain,
                    "mega_events": merged_mega,
                }
            )

    return turns


def extract_team_rosters(
    battle_turn_frames: Iterable[tuple[int, float, "np.ndarray"]],  # type: ignore[name-defined]
    ocr: OcrEngine | None = None,
    sample_every_n: int = 30,
) -> list[Team]:
    """OCR hp_row crops during BATTLE_TURN to build roster lists.

    v0.5: Only ``pokemon``-classified tokens are accepted (threshold 0.85).
    Timer values, HP numbers, and narrative text are all dropped before
    contributing to the roster.

    Samples BATTLE_TURN frames every *sample_every_n* frames.  For each side
    and slot (active/ally), classifies tokens and accumulates canonical names
    with frequency and max confidence.  Returns top-4 per side.
    """
    ocr_engine = ocr or OcrEngine()

    # {side: {canonical_name: [confidence, ...]}}
    side_name_confs: dict[str, dict[str, list[float]]] = {
        "player1": {},
        "player2": {},
    }

    frame_count = 0
    for _fi, _ts, bgr in battle_turn_frames:
        if frame_count % sample_every_n != 0:
            frame_count += 1
            continue
        frame_count += 1

        for side in ("player1", "player2"):
            store = side_name_confs[side]
            for slot in ("active", "ally"):
                tokens = ocr_engine.recognize(
                    crop_pokemon_name(bgr, side, slot),  # type: ignore[arg-type]
                    kind="pokemon_name",
                )
                for tok in tokens:
                    if tok.confidence < _ROSTER_TOKEN_CONFIDENCE_FLOOR:
                        continue
                    kind, canonical, score = classify_token(
                        tok.text, pokemon_threshold=_POKEMON_FUZZY_THRESHOLD
                    )
                    if kind == "pokemon" and canonical:
                        store.setdefault(canonical, []).append(tok.confidence)

    def _to_team(label: Literal["player1", "player2"]) -> Team | None:
        store = side_name_confs[label]
        if not store:
            return None

        # Sort by frequency × max_confidence descending; take up to 6
        # (VGC doubles: bring 6, select 4 — but switches gradually reveal
        # all 4 selected, occasionally with mid-battle Pokemon shown via
        # animation overlays).  Min-frames floor filters one-shot noise.
        scored = [
            (name, len(confs), max(confs), sum(confs) / len(confs))
            for name, confs in store.items()
            if len(confs) >= _ROSTER_MIN_FRAMES
        ]
        scored.sort(key=lambda x: (x[1] * x[2]), reverse=True)
        top_pokemon = scored[:6]

        pokemon: list[Pokemon] = [
            Pokemon(
                name=name,
                owner_team=label,
                confidence=avg_conf,
                uncertain=avg_conf < 0.9,
            )
            for name, _freq, _max_conf, avg_conf in top_pokemon
        ]

        uncertain = len(pokemon) < 2
        # selected_indices is the 4 fielded Pokemon (VGC doubles pick 4 of 6).
        # Without TEAM_PREVIEW slot OCR we can't distinguish brought-vs-fielded;
        # take the top-ranked indices as a proxy (most-frequent OCR hits ≈ most
        # time on field).  Cap at 4 to satisfy the model's selected_indices
        # constraint.
        selected = list(range(min(4, len(pokemon))))
        return Team(
            label=label,
            pokemon=pokemon,
            selected_indices=selected,
            uncertain=uncertain,
        )

    teams: list[Team] = []
    for side_label in ("player1", "player2"):
        team = _to_team(side_label)  # type: ignore[arg-type]
        if team is not None:
            teams.append(team)
    return teams


def derive_winner(
    result_frame_text_tokens: list[str],
) -> Literal["player1", "player2"] | None:
    """Derive the winner from OCR tokens on the BATTLE_RESULT screen.

    MVP assumption: the viewpoint is always player1's perspective, so
    win-keywords → ``"player1"``, lose-keywords → ``"player2"``.

    NOTE: keyword sets may need expansion as more videos are processed.
    """
    for text in result_frame_text_tokens:
        lower = text.lower()
        for kw in _WIN_KEYWORDS:
            if kw.lower() in lower:
                return "player1"
        for kw in _LOSE_KEYWORDS:
            if kw.lower() in lower:
                return "player2"
    return None
