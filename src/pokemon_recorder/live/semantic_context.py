"""Contextual enrichment for live semantic events."""

from __future__ import annotations

from typing import Any

_STAT_CONTEXT_WINDOW_SECONDS = 5.0
_MIN_ACTOR_CONFIDENCE = 0.8


def resolve_stat_change_from_snapshot(
    payload: dict[str, Any],
    snapshot: dict[str, Any],
) -> dict[str, Any] | None:
    """Resolve a corrupted actorless stat change from a nearby visible state snapshot."""
    if not _needs_stat_context(payload):
        return None
    if abs(float(payload.get("timestamp") or 0.0) - float(snapshot.get("timestamp") or 0.0)) > (
        _STAT_CONTEXT_WINDOW_SECONDS
    ):
        return None
    side = _side_from_raw_text(payload.get("raw_text") or [])
    if side is None:
        return None
    actor = _single_visible_actor(snapshot.get("slots") or [], side)
    if actor is None:
        return None
    return {**payload, "actor": actor, "uncertain": False}


def _needs_stat_context(payload: dict[str, Any]) -> bool:
    effect = str(payload.get("effect") or "")
    return (
        payload.get("kind") == "stat_change"
        and bool(payload.get("uncertain"))
        and not payload.get("actor")
        and ("提高" in effect or "降低" in effect)
    )


def _side_from_raw_text(raw_text: list[Any]) -> str | None:
    for text in raw_text:
        compact = str(text).strip()
        if compact.startswith("对手的"):
            return "player2"
    return None


def _single_visible_actor(slots: list[Any], side: str) -> str | None:
    names = {
        str(slot.get("pokemon"))
        for slot in slots
        if isinstance(slot, dict) and slot.get("side") == side and slot.get("pokemon")
        and float(slot.get("confidence") or 0.0) >= _MIN_ACTOR_CONFIDENCE
    }
    if len(names) != 1:
        return None
    return next(iter(names))
