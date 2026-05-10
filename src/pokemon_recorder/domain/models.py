"""Domain models for Pokemon Champions Battle Recorder.

All models use ``extra="forbid"`` (Pydantic v2) so unknown fields surface as
``ValidationError`` rather than being silently ignored.

``deterministic_id`` is defined here (alongside the models that use it) so
the import graph stays simple: ``storage.repository`` imports from here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_serializer, model_validator


# ---------------------------------------------------------------------------
# ID helper (N6)
# ---------------------------------------------------------------------------


def deterministic_id(video_basename: str, start_frame: int) -> str:
    """Return a stable, filesystem-safe battle ID.

    Format: ``{video_stem}-{start_frame:08d}``
    Example: ``BV12YowBoEnk-00001234``
    """
    return f"{Path(video_basename).stem}-{start_frame:08d}"


# ---------------------------------------------------------------------------
# Base config shared by every model
# ---------------------------------------------------------------------------

_FORBID = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class VideoSource(BaseModel):
    """Metadata about the source video file."""

    model_config = _FORBID

    path: str
    fps: float
    resolution: tuple[int, int]
    duration_seconds: float
    downloaded_from: str | None = None


class Pokemon(BaseModel):
    """A single Pokemon on one of the two teams."""

    model_config = _FORBID

    name: str
    owner_team: Literal["player1", "player2"]
    level: int | None = None
    item: str | None = None
    ability: str | None = None
    moves: list[str] = Field(default_factory=list)
    confidence: float = 1.0
    uncertain: bool = False


class Move(BaseModel):
    """A named move, optionally typed."""

    model_config = _FORBID

    name: str
    type: str | None = None


class Team(BaseModel):
    """One player's team of up to 6 Pokemon.

    The maximum of 6 is the competitive rule; teams with fewer than 6
    confidently-identified Pokemon are still emitted, with affected
    ``Pokemon.uncertain = True``.

    ``selected_indices`` records which Pokemon (by index into ``pokemon``) the
    player chose at TEAM_PREVIEW for VGC doubles (max 4 of 6).
    ``uncertain`` is True when fewer than 4 selections were detected.
    """

    model_config = _FORBID

    label: Literal["player1", "player2"]
    pokemon: list[Pokemon] = Field(default_factory=list)
    selected_indices: list[int] = Field(default_factory=list)
    uncertain: bool = False

    @field_validator("pokemon")
    @classmethod
    def max_six_pokemon(cls, v: list[Pokemon]) -> list[Pokemon]:
        if len(v) > 6:
            raise ValueError("A team may have at most 6 Pokemon.")
        return v

    @field_validator("selected_indices")
    @classmethod
    def validate_selected_indices(cls, v: list[int], info) -> list[int]:
        if len(v) > 4:
            raise ValueError("selected_indices may contain at most 4 entries (VGC doubles pick 4 of 6).")
        return v

    @model_validator(mode="after")
    def validate_selected_indices_bounds(self) -> "Team":
        for idx in self.selected_indices:
            if idx < 0 or idx >= len(self.pokemon):
                raise ValueError(
                    f"selected_indices entry {idx} is out of range "
                    f"for a team of {len(self.pokemon)} Pokemon."
                )
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def selected(self) -> list[Pokemon]:
        """Return the Pokemon chosen at team preview (by index)."""
        return [self.pokemon[i] for i in self.selected_indices]

    @model_serializer(mode="wrap")
    def _exclude_computed(self, handler: Any) -> dict[str, Any]:
        """Exclude the ``selected`` computed field from serialization.

        ``selected`` is derived from ``selected_indices + pokemon``, so
        round-tripping it would cause an ``extra='forbid'`` validation error.
        """
        data = handler(self)
        data.pop("selected", None)
        return data


class Turn(BaseModel):
    """One discrete game turn extracted from the video.

    ``index`` is the global action index across the whole battle.
    ``game_turn`` is 1-indexed; multiple Turn records may share the same
    game_turn (doubles: up to 4 actions per game_turn).
    """

    model_config = _FORBID

    index: int
    game_turn: int = 1
    actor_pokemon: str | None
    move: str | None
    target_pokemon: str | None
    damage: int | None
    crit_flag: bool = False
    miss_flag: bool = False
    faint_event: str | None = None  # canonical name of the Pokemon that fainted, if any
    narrative_events: list[str] = Field(default_factory=list)
    """Free-text events from OCR that don't fit move/damage/flag schema:
    switch announcements, effectiveness commentary, item activations, etc.
    Always populated AFTER moves/flags/damage are assigned."""
    weather_events: list[str] = Field(default_factory=list)
    """Weather state announcements seen in the turn banner (e.g. 沙尘暴正在咆哮！)."""
    terrain_events: list[str] = Field(default_factory=list)
    """Terrain state announcements seen in the turn banner (e.g. 脚下出现了精神场地！)."""
    mega_events: list[str] = Field(default_factory=list)
    """Mega Evolution announcements seen during the turn."""
    frame_range: tuple[int, int]
    confidence: float = 1.0
    uncertain: bool = False


class BattleRecord(BaseModel):
    """The canonical record for a single detected battle."""

    model_config = _FORBID

    id: str
    video: VideoSource
    start_frame: int
    end_frame: int
    teams: list[Team] = Field(default_factory=list)
    turns: list[Turn] = Field(default_factory=list)
    winner: Literal["player1", "player2"] | None = None
    all_weather_events: list[str] = Field(default_factory=list)
    """Union of weather_events across all turns, deduplicated and sorted."""
    all_terrain_events: list[str] = Field(default_factory=list)
    """Union of terrain_events across all turns, deduplicated and sorted."""
    all_mega_events: list[str] = Field(default_factory=list)
    """Union of mega_events across all turns, deduplicated and sorted."""
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
