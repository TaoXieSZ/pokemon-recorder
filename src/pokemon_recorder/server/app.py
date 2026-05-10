"""FastAPI dashboard for browsing battle reports.

Endpoints:
    GET /                    — static dashboard (vanilla HTML/JS, no build step)
    GET /api/battles         — list summary of every report in the reports dir
    GET /api/battles/{id}    — full battle JSON for one report

Reports are read fresh on every request so the dashboard stays in sync as the
main pipeline writes new files.  No caching, no DB — the JSON files on disk are
the source of truth.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

__all__ = ["create_app"]

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_ID_RE = re.compile(
    r"^[^/\\\x00]+-\d{8}$"
)
# Defense in depth: rejects path separators and NUL.  The route handler
# additionally resolves the target path and re-checks that it lives under
# `reports_path` after symlink expansion (see `get_battle`), so we can be
# permissive about CJK / punctuation that legitimately appears in video
# filenames (e.g. "【】!#" or full-width brackets).


def _load_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Compact summary used in the list view."""
    teams = report.get("teams") or []
    return {
        "id": report.get("id"),
        "start_frame": report.get("start_frame"),
        "end_frame": report.get("end_frame"),
        "winner": report.get("winner"),
        "turn_count": len(report.get("turns") or []),
        "teams": [
            {
                "label": t.get("label"),
                "pokemon": [p.get("name") for p in (t.get("pokemon") or [])],
                "uncertain": t.get("uncertain", False),
            }
            for t in teams
        ],
        "weather_events": report.get("all_weather_events") or [],
        "terrain_events": report.get("all_terrain_events") or [],
        "mega_events": report.get("all_mega_events") or [],
        "video_path": (report.get("video") or {}).get("path"),
        "generated_at": report.get("generated_at"),
    }


def create_app(reports_dir: Path | str = "data/reports") -> FastAPI:
    """Build a FastAPI app that serves reports from *reports_dir*.

    The directory is resolved on each request so the dashboard reflects new
    files without an app restart.
    """
    reports_path = Path(reports_dir).resolve()

    app = FastAPI(title="pokemon-recorder dashboard", version="0.1.0")

    @app.get("/api/battles")
    def list_battles() -> dict[str, Any]:
        if not reports_path.is_dir():
            return {"reports_dir": str(reports_path), "battles": []}
        battles: list[dict[str, Any]] = []
        for f in sorted(reports_path.glob("*.json")):
            try:
                report = _load_report(f)
            except (json.JSONDecodeError, OSError):
                continue
            battles.append(_summarize(report))
        battles.sort(key=lambda b: (b.get("video_path") or "", b.get("start_frame") or 0))
        return {"reports_dir": str(reports_path), "battles": battles}

    @app.get("/api/battles/{battle_id}")
    def get_battle(battle_id: str) -> dict[str, Any]:
        # Defend against path traversal: only accept the documented id shape.
        if not _ID_RE.match(battle_id):
            raise HTTPException(status_code=400, detail="invalid battle id")
        target = reports_path / f"{battle_id}.json"
        if not target.is_file():
            raise HTTPException(status_code=404, detail="battle not found")
        # Resolve and re-check containment after symlink expansion.
        resolved = target.resolve()
        if reports_path not in resolved.parents:
            raise HTTPException(status_code=400, detail="invalid path")
        return _load_report(resolved)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC_DIR / "index.html")

    @app.get("/replay/{battle_id}")
    def replay(battle_id: str) -> FileResponse:
        # battle_id validation happens client-side when fetching the JSON via
        # /api/battles/{id}; this route just serves the static page shell.
        return FileResponse(_STATIC_DIR / "replay.html")

    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")

    return app
