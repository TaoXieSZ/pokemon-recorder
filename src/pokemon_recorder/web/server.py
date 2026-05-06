"""FastAPI web dashboard — battle list, detail, and embedded video playback.

Path-traversal hardening (H1):
  /api/video/{battle_id} resolves the video path to its canonical form and
  checks it against an allowlist before serving.  Default allowlist:
    - <cwd>/data/raw
    - ~/Movies
    - ~/Videos
  Override via env POKEMON_RECORDER_VIDEO_ROOTS (os.pathsep-separated).
  Returns 403 if the resolved path is outside every allowlist root.

Reports directory:
  Read from env POKEMON_RECORDER_REPORTS_DIR or default <cwd>/data/reports.
  Cached in app.state on startup.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pokemon_recorder.storage import repository

# ---------------------------------------------------------------------------
# battle_id validation (S2)
# ---------------------------------------------------------------------------

_BATTLE_ID_RE = re.compile(r"^[A-Za-z0-9_.~-]+-\d{8}$")


def _validate_battle_id(battle_id: str) -> None:
    """Raise HTTP 400 if *battle_id* does not match the safe pattern."""
    if not _BATTLE_ID_RE.match(battle_id):
        raise HTTPException(status_code=400, detail="invalid battle_id")

# ---------------------------------------------------------------------------
# Allowlist helpers (H1)
# ---------------------------------------------------------------------------


def _video_root_allowlist() -> list[Path]:
    """Return the canonical list of allowed video roots.

    Override via env POKEMON_RECORDER_VIDEO_ROOTS (colon-separated on Unix,
    semicolon on Windows — uses os.pathsep).
    """
    raw = os.environ.get("POKEMON_RECORDER_VIDEO_ROOTS")
    if raw is not None:
        return [Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()]
    return [
        (Path.cwd() / "data" / "raw").resolve(),
        (Path.home() / "Movies").resolve(),
        (Path.home() / "Videos").resolve(),
    ]


def _is_path_allowed(target: Path, roots: list[Path]) -> bool:
    """Return True iff the resolved *target* is inside at least one *root*."""
    resolved = target.resolve()
    for root in roots:
        try:
            resolved.relative_to(root)
            return True
        except ValueError:
            continue
    return False


# ---------------------------------------------------------------------------
# Static-file directory helper
# ---------------------------------------------------------------------------


def _static_dir() -> Path:
    return Path(__file__).parent / "static"


# ---------------------------------------------------------------------------
# App construction
# ---------------------------------------------------------------------------

app = FastAPI(title="Pokemon Recorder Dashboard")


def _reports_dir() -> Path:
    """Return the current reports directory, reading env at call time.

    Reading at call time (rather than caching at startup) allows tests to
    override POKEMON_RECORDER_REPORTS_DIR between requests without restarting
    the app.
    """
    raw = os.environ.get("POKEMON_RECORDER_REPORTS_DIR")
    if raw:
        d = Path(raw).expanduser().resolve()
    else:
        d = (Path.cwd() / "data" / "reports").resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


# Mount static files (JS, CSS, etc.)
_static = _static_dir()
if _static.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static)), name="static")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_html = _static_dir() / "index.html"
    if not index_html.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(str(index_html))


@app.get("/api/battles")
async def list_battles() -> list[dict[str, Any]]:
    """Return a summary list of all recorded battles."""
    reports_dir = _reports_dir()
    records = repository.list_battles(reports_dir)
    return [
        {
            "id": r.id,
            "video_path": r.video.path,
            "generated_at": r.generated_at.isoformat(),
            "turn_count": len(r.turns),
            "winner": r.winner,
        }
        for r in records
    ]


@app.get("/api/battles/{battle_id}")
async def get_battle(battle_id: str) -> dict[str, Any]:
    """Return the full BattleRecord JSON for *battle_id*."""
    _validate_battle_id(battle_id)
    reports_dir = _reports_dir()
    json_path = reports_dir / f"{battle_id}.json"
    if not json_path.is_file():
        raise HTTPException(status_code=404, detail="Battle not found")
    record = repository.load_battle(json_path)
    return record.model_dump(mode="json")


@app.get("/api/video/{battle_id}")
async def stream_video(battle_id: str) -> FileResponse:
    """Stream the source video for *battle_id* with Range-request support.

    H1: Enforces canonical-path allowlist.  Returns 403 if the video file
    is outside every configured root; 404 if the record or file is missing.
    """
    _validate_battle_id(battle_id)
    reports_dir = _reports_dir()
    json_path = reports_dir / f"{battle_id}.json"
    if not json_path.is_file():
        raise HTTPException(status_code=404, detail="Battle not found")

    record = repository.load_battle(json_path)
    video_path = Path(record.video.path)

    # Resolve relative paths against CWD
    if not video_path.is_absolute():
        video_path = Path.cwd() / video_path

    resolved = video_path.resolve()

    # H1: allowlist check
    roots = _video_root_allowlist()
    if not _is_path_allowed(resolved, roots):
        raise HTTPException(
            status_code=403,
            detail="video path outside allowlist",
        )

    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="video file not found")

    # Starlette's FileResponse natively handles Range requests (206 Partial Content).
    return FileResponse(str(resolved))
