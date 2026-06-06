"""Live HP row OCR parsing helpers."""

from __future__ import annotations

import re
from typing import Literal

import cv2
import numpy as np

from pokemon_recorder.live.events import LiveHpObservation
from pokemon_recorder.pipeline.ocr import OcrToken, crop_combined_hp
from pokemon_recorder.pipeline.token_classifier import classify_token

_HP_VALUE_RE = re.compile(r"^(\d{1,3})/(\d{1,3})$")
_HP_PERCENT_RE = re.compile(r"^(\d{1,3})%$")
_MIN_NAME_TOKEN_CONFIDENCE = 0.50
_HP_ROW_POKEMON_THRESHOLD = 0.90
_MIN_BAR_RUN_WIDTH = 20
_MIN_BAR_PERCENT_FOR_VISUAL_FALLBACK = 0.20
_MIN_BAR_ROW_AGREEMENT = 3
_BAR_Y_MIN = 0.56
_BAR_Y_MAX = 0.72
_BAR_X_MIN = 0.25
_BAR_X_MAX = 0.98
_BAR_FULL_WIDTH_FRACTION = {
    "player1": 0.552,
    "player2": 0.585,
}


def crop_live_hp_slot(
    frame: np.ndarray,
    side: Literal["player1", "player2"],
    slot: Literal["active", "ally"],
) -> np.ndarray:
    """Crop one visible doubles HP slot from the live capture profile.

    The offline crop helper splits the combined HP anchor vertically, matching
    older report extraction assumptions.  The capture-card battle HUD uses two
    side-by-side doubles slots, so live HP scans need a horizontal split.
    """

    combined = crop_combined_hp(frame, side)
    if combined.size == 0:
        return combined
    midpoint = max(1, combined.shape[1] // 2)
    if slot == "active":
        return combined[:, :midpoint]
    return combined[:, midpoint:]


def parse_hp_observation(
    *,
    frame_index: int,
    timestamp: float,
    side: Literal["player1", "player2"],
    slot: Literal["active", "ally"],
    tokens: list[OcrToken],
) -> LiveHpObservation | None:
    """Return a conservative HP observation from one row of OCR tokens."""

    raw_text: list[str] = []
    selected_confidences: list[float] = []
    pokemon: str | None = None
    current_hp: int | None = None
    max_hp: int | None = None
    percent: int | None = None

    for token in tokens:
        text = token.text.strip()
        if not text:
            continue
        kind, canonical, _score = classify_token(text)
        if kind == "pokemon" and canonical:
            pokemon = canonical
            raw_text.append(text)
            selected_confidences.append(token.confidence)
            continue
        if kind == "hp_value":
            match = _HP_VALUE_RE.match(text)
            if match is None:
                continue
            cur, max_value = int(match.group(1)), int(match.group(2))
            if cur > max_value or max_value < 10:
                continue
            current_hp = cur
            max_hp = max_value
            percent = round((cur / max_value) * 100) if max_value else None
            raw_text.append(text)
            selected_confidences.append(token.confidence)
            continue
        if kind == "hp_percent":
            match = _HP_PERCENT_RE.match(text)
            if match is None:
                continue
            pct = int(match.group(1))
            if 0 <= pct <= 100:
                percent = pct
                raw_text.append(text)
                selected_confidences.append(token.confidence)

    if current_hp is None and percent is None:
        return None
    confidence = sum(selected_confidences) / len(selected_confidences) if selected_confidences else 0.0
    return LiveHpObservation(
        frame_index=frame_index,
        timestamp=timestamp,
        side=side,
        slot=slot,
        pokemon=pokemon,
        current_hp=current_hp,
        max_hp=max_hp,
        percent=percent,
        confidence=confidence,
        raw_text=raw_text,
    )


def parse_hp_pokemon_name(tokens: list[OcrToken]) -> str | None:
    """Return the best Pokemon name visible in an HP row, if any.

    Live capture often reads the name label but not the HP digits.  The visual
    bar fallback can still use that name to make subsequent HP changes useful.
    """

    best_name: str | None = None
    best_score = 0.0
    for token in tokens:
        text = token.text.strip()
        if not text or token.confidence < _MIN_NAME_TOKEN_CONFIDENCE:
            continue
        kind, canonical, score = classify_token(text, pokemon_threshold=_HP_ROW_POKEMON_THRESHOLD)
        combined_score = score * token.confidence
        if kind == "pokemon" and canonical and combined_score > best_score:
            best_name = canonical
            best_score = combined_score
    return best_name


def estimate_hp_observation_from_bar(
    *,
    frame_index: int,
    timestamp: float,
    side: Literal["player1", "player2"],
    slot: Literal["active", "ally"],
    crop: np.ndarray,
    pokemon: str | None = None,
) -> LiveHpObservation | None:
    """Estimate HP percent from a colored HP bar when OCR finds no text."""

    if crop.size == 0 or crop.ndim != 3:
        return None
    width = _estimate_bar_width(crop, side)
    if width is None:
        return None
    full_width = _calibrated_full_width(crop, side)
    percent = (
        100
        if width >= full_width * 0.96
        else max(1, min(100, round((width / full_width) * 100)))
    )
    return LiveHpObservation(
        frame_index=frame_index,
        timestamp=timestamp,
        side=side,
        slot=slot,
        pokemon=pokemon,
        percent=percent,
        confidence=0.58,
        raw_text=[
            *([] if pokemon is None else [pokemon]),
            f"hp-bar-estimate:{width}/{full_width}",
        ],
    )


def _estimate_bar_width(crop: np.ndarray, side: Literal["player1", "player2"]) -> int | None:
    mask = _colored_hp_mask(crop)
    y0 = int(crop.shape[0] * _BAR_Y_MIN)
    y1 = max(y0 + 1, int(crop.shape[0] * _BAR_Y_MAX))
    full_width = _calibrated_full_width(crop, side)
    min_width = max(_MIN_BAR_RUN_WIDTH, int(full_width * _MIN_BAR_PERCENT_FOR_VISUAL_FALLBACK))
    max_reasonable_width = int(full_width * 1.06)
    min_x = int(crop.shape[1] * _BAR_X_MIN)
    max_x = int(crop.shape[1] * _BAR_X_MAX)
    candidates: list[int] = []
    for row in mask[y0:y1]:
        xs = np.where(row)[0]
        for start, end, _weight in _runs(xs, None):
            width = int(end - start + 1)
            if start >= min_x and end <= max_x and min_width <= width <= max_reasonable_width:
                candidates.append(width)
    if len(candidates) < _MIN_BAR_ROW_AGREEMENT:
        return None
    return max(candidates)


def _colored_hp_mask(crop: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    return (
        (saturation > 70)
        & (value > 120)
        & (
            ((hue >= 20) & (hue <= 95))
            | (hue <= 10)
            | (hue >= 170)
        )
    )


def _calibrated_full_width(crop: np.ndarray, side: Literal["player1", "player2"]) -> int:
    fraction = _BAR_FULL_WIDTH_FRACTION[side]
    return max(_MIN_BAR_RUN_WIDTH, int(crop.shape[1] * fraction))


def _runs(xs: np.ndarray, hist: np.ndarray | None) -> list[tuple[int, int, int]]:
    if len(xs) == 0:
        return []
    runs: list[tuple[int, int, int]] = []
    start = prev = int(xs[0])
    for raw_x in xs[1:]:
        x = int(raw_x)
        if x == prev + 1:
            prev = x
            continue
        weight = prev - start + 1 if hist is None else int(hist[start : prev + 1].sum())
        runs.append((start, prev, weight))
        start = prev = x
    weight = prev - start + 1 if hist is None else int(hist[start : prev + 1].sum())
    runs.append((start, prev, weight))
    return runs
