"""JSON + Markdown persistence for BattleRecord.

Saves paired ``.json`` (canonical, machine-readable) and ``.md``
(human-readable summary) files under a configured output directory.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pokemon_recorder.domain.models import BattleRecord, deterministic_id

log = logging.getLogger(__name__)

_MAX_REPORT_BYTES = 10 * 1024 * 1024  # 10 MiB


def save_battle(record: BattleRecord, out_dir: Path) -> tuple[Path, Path]:
    """Persist *record* as JSON + Markdown under *out_dir*.

    If ``record.id`` is empty the deterministic ID is computed from the video
    path and ``start_frame`` before writing.

    Returns ``(json_path, md_path)``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure ID is set (shouldn't be empty in practice, but be defensive)
    if not record.id:
        record = record.model_copy(
            update={"id": deterministic_id(record.video.path, record.start_frame)}
        )

    json_path = out_dir / f"{record.id}.json"
    md_path = out_dir / f"{record.id}.md"

    json_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(record), encoding="utf-8")

    return json_path, md_path


def load_battle(json_path: Path) -> BattleRecord:
    """Load and validate a ``BattleRecord`` from *json_path*.

    Raises ``ValueError`` if the file exceeds ``_MAX_REPORT_BYTES`` to prevent
    OOM from hostile or corrupted JSON files.
    """
    size = json_path.stat().st_size
    if size > _MAX_REPORT_BYTES:
        raise ValueError(
            f"{json_path} is {size} bytes, exceeds cap of {_MAX_REPORT_BYTES}"
        )
    return BattleRecord.model_validate_json(json_path.read_text(encoding="utf-8"))


def list_battles(reports_dir: Path) -> list[BattleRecord]:
    """Return all ``BattleRecord`` objects found under *reports_dir*.

    Results are sorted by ``generated_at`` descending (most recent first).
    """
    records: list[BattleRecord] = []
    for json_path in reports_dir.glob("*.json"):
        try:
            records.append(load_battle(json_path))
        except Exception as exc:
            # Skip malformed files rather than crashing the whole list
            log.warning("Skipping %s: %s", json_path, exc)
            continue
    records.sort(key=lambda r: r.generated_at, reverse=True)
    return records


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _render_markdown(record: BattleRecord) -> str:
    lines: list[str] = []

    lines.append(f"# Battle {record.id}")
    lines.append("")
    lines.append(f"**Video:** `{record.video.path}`")
    if record.video.downloaded_from:
        lines.append(f"**Source:** {record.video.downloaded_from}")
    lines.append(
        f"**Frames:** {record.start_frame} – {record.end_frame}  "
        f"| **FPS:** {record.video.fps}  "
        f"| **Duration:** {record.video.duration_seconds:.1f}s"
    )
    lines.append(f"**Winner:** {record.winner or 'unknown'}")
    lines.append(f"**Generated at:** {record.generated_at.isoformat()}")
    lines.append("")

    # Teams
    lines.append("## Teams")
    lines.append("")
    for team in record.teams:
        names = ", ".join(p.name for p in team.pokemon) or "(none)"
        lines.append(f"- **{team.label}:** {names}")
    lines.append("")

    # Battle-level events — surfaces aggregated weather/terrain/mega
    # transitions so the reviewer can scan at a glance without grepping JSON.
    if (
        record.all_weather_events
        or record.all_terrain_events
        or record.all_mega_events
    ):
        lines.append("## Battle Events")
        lines.append("")
        if record.all_weather_events:
            lines.append(f"- **weather:** {', '.join(record.all_weather_events)}")
        if record.all_terrain_events:
            lines.append(f"- **terrain:** {', '.join(record.all_terrain_events)}")
        if record.all_mega_events:
            lines.append(f"- **mega:** {', '.join(record.all_mega_events)}")
        lines.append("")

    # Turns table
    lines.append("## Turns")
    lines.append("")
    lines.append(f"Total turns: {len(record.turns)}")
    lines.append("")
    lines.append("| index | actor | move | target | damage | flags |")
    lines.append("|-------|-------|------|--------|--------|-------|")
    for turn in record.turns:
        flags: list[str] = []
        if turn.crit_flag:
            flags.append("crit")
        if turn.miss_flag:
            flags.append("miss")
        if turn.faint_event:
            flags.append(f"faint:{turn.faint_event}")
        for event in turn.weather_events:
            flags.append(f"weather:{event}")
        for event in turn.terrain_events:
            flags.append(f"terrain:{event}")
        for event in turn.mega_events:
            flags.append(f"mega:{event}")
        lines.append(
            f"| {turn.index} "
            f"| {turn.actor_pokemon or ''} "
            f"| {turn.move or ''} "
            f"| {turn.target_pokemon or ''} "
            f"| {turn.damage if turn.damage is not None else ''} "
            f"| {', '.join(flags)} |"
        )

    return "\n".join(lines) + "\n"
