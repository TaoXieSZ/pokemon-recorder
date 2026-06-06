"""Live battle session accumulation and local persistence."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pokemon_recorder.live.events import (
    LiveBattleSession,
    LiveBattleStateSnapshot,
    LiveDamageLink,
    LiveHpObservation,
    LiveOcrLine,
    LiveSemanticEvent,
)
from pokemon_recorder.live.semantic_context import resolve_stat_change_from_snapshot


class LiveSessionRecorder:
    """Owns the current live battle transcript and persists completed sessions."""

    def __init__(self, report_dir: Path | str = Path("data/reports/live")) -> None:
        self.report_dir = Path(report_dir)
        self.current: LiveBattleSession | None = None

    def start_battle(self, frame_index: int, timestamp: float) -> Path | None:
        saved = self.save_current()
        session_id = _session_id(frame_index, timestamp)
        self.current = LiveBattleSession(
            id=session_id,
            start_frame=frame_index,
            start_timestamp=timestamp,
        )
        return saved

    def end_battle(self, frame_index: int, timestamp: float) -> Path | None:
        if self.current is None:
            return None
        self.current.end_frame = frame_index
        self.current.end_timestamp = timestamp
        return self.save_current(clear=True)

    def add_raw_text(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        frame_index = int(payload.get("frame_index") or 0)
        timestamp = float(payload.get("timestamp") or 0.0)
        for text in payload.get("texts", []) or []:
            self.current.raw_lines.append(
                LiveOcrLine(frame_index=frame_index, timestamp=timestamp, text=str(text))
            )

    def add_semantic_event(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        event = LiveSemanticEvent.model_validate(
            self._resolve_with_recent_snapshots(dict(payload))
        )
        self.current.semantic_events.append(event)

    def add_hp_observation(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        self.current.hp_observations.append(LiveHpObservation.model_validate(payload))

    def add_damage_link(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        self.current.damage_links.append(LiveDamageLink.model_validate(payload))

    def add_state_snapshot(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        snapshot = LiveBattleStateSnapshot.model_validate(payload)
        self.current.state_snapshots.append(snapshot)
        self.current.damage_links = list(snapshot.damage_links)
        self._resolve_pending_stat_changes(snapshot)

    def add_turn(self, payload: dict[str, Any]) -> None:
        if self.current is None:
            return
        self.current.turns.append(dict(payload))

    def save_current(self, *, clear: bool = False) -> Path | None:
        if self.current is None or not self.current.has_content():
            if clear:
                self.current = None
            return None
        session = self.current
        out_dir = self.report_dir / session.id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "session.json").write_text(session.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "transcript.md").write_text(_render_transcript(session), encoding="utf-8")
        if clear:
            self.current = None
        return out_dir

    def _resolve_with_recent_snapshots(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.current is None:
            return payload
        for snapshot in reversed(self.current.state_snapshots[-5:]):
            resolved = resolve_stat_change_from_snapshot(payload, snapshot.model_dump())
            if resolved is not None:
                return resolved
        return payload

    def _resolve_pending_stat_changes(self, snapshot: LiveBattleStateSnapshot) -> None:
        if self.current is None:
            return
        snapshot_payload = snapshot.model_dump()
        for idx, event in enumerate(self.current.semantic_events):
            resolved = resolve_stat_change_from_snapshot(event.model_dump(), snapshot_payload)
            if resolved is not None:
                self.current.semantic_events[idx] = LiveSemanticEvent.model_validate(resolved)


def _session_id(frame_index: int, timestamp: float) -> str:
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{now}-frames-{frame_index}-ts-{timestamp:.1f}".replace(".", "p")


def _render_transcript(session: LiveBattleSession) -> str:
    lines = [
        f"# Live Battle {session.id}",
        "",
        f"- Start: frame {session.start_frame}, {session.start_timestamp:.1f}s",
    ]
    if session.end_frame is not None:
        lines.append(f"- End: frame {session.end_frame}, {session.end_timestamp or 0.0:.1f}s")
    lines.extend(["", "## Semantic Events", ""])
    if not session.semantic_events:
        lines.append("(none)")
    for event in session.semantic_events:
        lines.append(f"- {_format_event(event)}")
    lines.extend(["", "## HP Observations", ""])
    if not session.hp_observations:
        lines.append("(none)")
    for observation in session.hp_observations:
        lines.append(f"- {_format_hp_observation(observation)}")
    lines.extend(["", "## HP Changes", ""])
    hp_changes = [
        change
        for snapshot in session.state_snapshots
        for change in snapshot.hp_changes
    ]
    if not hp_changes:
        lines.append("(none)")
    for change in hp_changes:
        lines.append(f"- {_format_hp_change(change.model_dump())}")
    lines.extend(["", "## Damage Links", ""])
    if not session.damage_links:
        lines.append("(none)")
    for link in session.damage_links:
        lines.append(f"- {_format_damage_link(link)}")
    lines.extend(["", "## Raw OCR", ""])
    if not session.raw_lines:
        lines.append("(none)")
    for line in session.raw_lines:
        lines.append(f"- `{line.frame_index}` {line.timestamp:.1f}s: {line.text}")
    return "\n".join(lines) + "\n"


def _format_event(event: LiveSemanticEvent) -> str:
    bits: list[str] = [event.kind]
    if event.actor:
        bits.append(event.actor)
    elif event.nickname:
        bits.append(f"{event.nickname}?")
    if event.move:
        bits.append(f"使出了 {event.move}")
    if event.target:
        bits.append(f"对 {event.target}")
    if event.damage is not None:
        bits.append(f"造成 {event.damage} 伤害")
    if event.effect:
        bits.append(event.effect)
    if event.uncertain:
        bits.append("(uncertain)")
    if event.raw_text:
        bits.append(f"[raw: {' / '.join(event.raw_text)}]")
    return " ".join(bits)


def _format_hp_observation(observation: LiveHpObservation) -> str:
    name = observation.pokemon or (
        f"{observation.nickname}?" if observation.nickname else f"{observation.side}/{observation.slot}"
    )
    hp = "?"
    if observation.current_hp is not None and observation.max_hp is not None:
        hp = f"{observation.current_hp}/{observation.max_hp}"
    elif observation.percent is not None:
        hp = f"{observation.percent}%"
    return (
        f"{observation.side}/{observation.slot} {name} HP {hp} "
        f"frame {observation.frame_index} ({observation.confidence:.2f})"
    )


def _format_hp_change(change: dict[str, Any]) -> str:
    name = _display_name(change)
    delta = int(change.get("delta") or 0)
    sign = "+" if delta > 0 else ""
    if change.get("mode") == "exact":
        previous = change.get("previous_current_hp")
        current = change.get("current_hp")
        suffix = f" ({previous}->{current})" if previous is not None and current is not None else ""
        return f"{name} HP {sign}{delta}{suffix} frame {change.get('frame_index')}"
    previous_percent = change.get("previous_percent")
    percent = change.get("percent")
    suffix = (
        f" ({previous_percent}%->{percent}%)"
        if previous_percent is not None and percent is not None
        else ""
    )
    return f"{name} HP {sign}{delta}%{suffix} frame {change.get('frame_index')}"


def _display_name(payload: dict[str, Any]) -> str:
    if payload.get("pokemon"):
        return str(payload["pokemon"])
    if payload.get("nickname"):
        return f"{payload['nickname']}?"
    return f"{payload.get('side')}/{payload.get('slot')}"


def _format_damage_link(link: LiveDamageLink) -> str:
    target = link.target_name or (
        f"{link.target_side}/{link.target_slot}" if link.target_side and link.target_slot else "unknown"
    )
    return (
        f"{link.status} damage={link.damage} target={target} "
        f"move={link.move or '?'} ko={link.ko_hint}"
    )
