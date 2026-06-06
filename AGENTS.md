# Repository Guidelines

## Project Structure & Module Organization

This repository uses a Python `src/` layout. Application code lives in
`src/pokemon_recorder/`: `cli.py` is the batch entrypoint, `domain/` contains
Pydantic models and Pokedex data, `pipeline/` handles video ingest, OCR, frame
classification, and turn extraction, `storage/` writes reports, and `web/` plus
`server/` provide browser-facing views. Tests live in `tests/`, with shared
fixtures in `tests/fixtures/`. Utility scripts and anchor configuration live in
`scripts/`. Runtime inputs and generated reports belong under `data/raw/` and
`data/reports/`; avoid committing large generated media or debug crops.

## Build, Test, and Development Commands

- `pip install -e ".[dev]"` installs the package with test and lint tooling.
- `pip install -e ".[live]"` adds optional macOS live overlay dependencies.
- `python -m pokemon_recorder path/to/video.mp4 --out data/reports` runs the
  offline recorder.
- `uvicorn pokemon_recorder.web.server:app --reload --port 8765` starts the
  dashboard at `http://localhost:8765`.
- `pytest -q -m "not slow"` runs the default test suite.
- `POKEMON_RECORDER_REFERENCE_VIDEO=data/raw/BV12YowBoEnk.mp4 pytest -q -m slow`
  runs the reference-video accuracy checks when local media is available.
- `ruff check src tests scripts` runs static linting.

## Coding Style & Naming Conventions

Target Python 3.11+. Follow the existing typed, small-module style and keep line
length at 100 characters, matching `pyproject.toml`. Use four-space indentation,
snake_case for functions and variables, PascalCase for classes, and descriptive
test names. Prefer existing domain models and pipeline helpers before adding new
abstractions. Keep browser assets in the existing static directories.

## Testing Guidelines

Tests use `pytest` with strict markers. Add unit tests beside the relevant
behavior in `tests/test_*.py`; integration or media-dependent tests should be
marked `slow` and skip cleanly when required files or environment variables are
missing. Update `tests/fixtures/expected_battle.json` only when intentionally
changing expected extraction behavior.

## Commit & Pull Request Guidelines

Recent history uses short, imperative, capitalized commit subjects such as
`Add live capture-card overlay module`. Keep each commit focused on one change
and explain behavior changes in the body when needed. Pull requests should
include a concise summary, test evidence, linked issues when applicable, and
screenshots or sample report output for UI/reporting changes. Call out any
manual data requirements, skipped slow tests, or anchor/fixture updates.

## Security & Configuration Tips

Processing is local-only; do not introduce network calls, credentials, or cloud
dependencies without explicit discussion. The dashboard should remain bound to
localhost, and video-serving paths must stay constrained by the configured root
allowlist.

## Agent Workflow Guidance

When work naturally moves between OMX phases, explicitly recommend the next
workflow before continuing. Keep the recommendation practical for new OMX users:
use `$plan` for scoping, `$ralph` for single-owner implementation plus
verification, `$team` for parallel multi-lane work, and `$cancel` when a mode
should be stopped cleanly.
