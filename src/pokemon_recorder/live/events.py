"""Lightweight live battle event models.

Live OCR emits partial facts before the offline turn extractor can confidently
assemble a full :class:`BattleRecord`.  These models keep that transcript
lossless enough for live review while allowing semantic highlights such as
damage and flinch events.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from typing import Any, Literal

from pydantic import BaseModel, Field

LiveSide = Literal["player1", "player2"]
LiveSlot = Literal["active", "ally"]
LiveEventKind = Literal[
    "move_used",
    "damage",
    "effect",
    "flinch",
    "stat_change",
    "mega",
    "switch",
    "raw",
    "unknown",
]
LiveDamageLinkStatus = Literal["resolved", "ambiguous", "unresolved"]


@dataclass(frozen=True)
class CaptureStarted:
    description: str


@dataclass(frozen=True)
class CaptureFailed:
    reason: str


@dataclass(frozen=True)
class BattleStarted:
    """First BATTLE_TURN frame observed since startup or last reset."""

    frame_index: int
    timestamp: float


@dataclass(frozen=True)
class BattleEnded:
    """A run of BATTLE_RESULT frames was observed."""

    frame_index: int
    timestamp: float
    winner: str | None = None


@dataclass(frozen=True)
class TurnEmitted:
    """Completed turn payload emitted by the live OCR pipeline."""

    turn: dict[str, Any] = dataclass_field(default_factory=dict)


class LiveOcrLine(BaseModel):
    """One raw OCR text line observed during live capture."""

    frame_index: int
    timestamp: float
    text: str


class LiveSemanticEvent(BaseModel):
    """A best-effort semantic event derived from raw OCR lines."""

    kind: LiveEventKind
    frame_index: int
    timestamp: float
    raw_text: list[str] = Field(default_factory=list)
    actor: str | None = None
    nickname: str | None = None
    side: LiveSide | None = None
    slot: LiveSlot | None = None
    move: str | None = None
    target: str | None = None
    damage: int | None = None
    effect: str | None = None
    uncertain: bool = False
    confidence: float = 1.0

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump()


class LiveHpObservation(BaseModel):
    """One visible HP/name observation from a live HP row crop."""

    frame_index: int
    timestamp: float
    side: LiveSide
    slot: LiveSlot
    pokemon: str | None = None
    nickname: str | None = None
    current_hp: int | None = None
    max_hp: int | None = None
    percent: int | None = None
    confidence: float = 1.0
    raw_text: list[str] = Field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump()


class LivePokemonSlotState(BaseModel):
    """Latest observed state for one visible live slot."""

    side: LiveSide
    slot: LiveSlot
    pokemon: str | None = None
    nickname: str | None = None
    current_hp: int | None = None
    max_hp: int | None = None
    percent: int | None = None
    last_damage: int | None = None
    last_observed_frame: int
    last_observed_timestamp: float
    confidence: float = 1.0


class LiveHpChange(BaseModel):
    """A conservative visible HP change between two observations."""

    frame_index: int
    timestamp: float
    side: LiveSide
    slot: LiveSlot
    pokemon: str | None = None
    nickname: str | None = None
    previous_current_hp: int | None = None
    current_hp: int | None = None
    previous_percent: int | None = None
    percent: int | None = None
    delta: int
    mode: Literal["exact", "percent"]
    confidence: float = 1.0
    raw_text: list[str] = Field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump()


class LiveDamageLink(BaseModel):
    """Observed damage event linked, or not linked, to a visible HP drop."""

    frame_index: int
    timestamp: float
    damage: int
    actor: str | None = None
    move: str | None = None
    target_side: LiveSide | None = None
    target_slot: LiveSlot | None = None
    target_name: str | None = None
    status: LiveDamageLinkStatus = "unresolved"
    ko_hint: str = "unknown"
    raw_text: list[str] = Field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump()


class LiveBattleStateSnapshot(BaseModel):
    """Compact state snapshot for overlay and session persistence."""

    frame_index: int
    timestamp: float
    slots: list[LivePokemonSlotState] = Field(default_factory=list)
    hp_changes: list[LiveHpChange] = Field(default_factory=list)
    damage_links: list[LiveDamageLink] = Field(default_factory=list)

    def as_payload(self) -> dict[str, Any]:
        return self.model_dump()


class LiveBattleSession(BaseModel):
    """Persistable transcript for one live battle window."""

    id: str
    start_frame: int
    start_timestamp: float
    end_frame: int | None = None
    end_timestamp: float | None = None
    raw_lines: list[LiveOcrLine] = Field(default_factory=list)
    semantic_events: list[LiveSemanticEvent] = Field(default_factory=list)
    hp_observations: list[LiveHpObservation] = Field(default_factory=list)
    damage_links: list[LiveDamageLink] = Field(default_factory=list)
    state_snapshots: list[LiveBattleStateSnapshot] = Field(default_factory=list)
    turns: list[dict[str, Any]] = Field(default_factory=list)

    def has_content(self) -> bool:
        return bool(
            self.raw_lines
            or self.semantic_events
            or self.hp_observations
            or self.damage_links
            or self.state_snapshots
            or self.turns
        )
