# Pokemon Champions Battle Recorder

An offline battle recorder for Pokemon Champions that extracts per-turn
structured data — move names, damage values, crit/miss/faint flags, and team
rosters — from replay videos via computer vision and OCR.  All processing is
local; no network calls, no cloud, no auth.
See `.omc/specs/deep-interview-pokemon-recorder.md` for the full specification
and `.omc/plans/consensus-pokemon-recorder.md` for the architecture plan.

---

## Status

MVP scaffolding complete; pipeline implemented.
**Needs at least one manual anchor-authoring pass** (Step 5.5, ~30–60 min) and
**at least one ground-truth labeling pass** (Step 12.5, ~1–2 h) before the
≥85 % accuracy gate is meaningful.
Until anchors are authored, the frame classifier returns OTHER for every frame
and no battles are detected.

---

## Install — macOS

```bash
pip install -e ".[dev]"
```

Python 3.11+ required.

## Install — Windows

```bash
pip install -e ".[dev]"
```

One-time prerequisite: **Microsoft Visual C++ Redistributable** is required by
some native wheels (PyAV, OpenCV).  It is already installed on most Windows
machines; download from https://aka.ms/vs/17/release/vc_redist.x64.exe if
`pip install` fails with a DLL-not-found error.

---

## Run the CLI

```bash
python -m pokemon_recorder path/to/video.mp4 --out data/reports
```

Full options:

| Flag | Default | Description |
|---|---|---|
| `--out DIR` | `data/reports` | Output directory for JSON + Markdown reports |
| `--target-fps FPS` | `4.0` | Sub-sampling rate (use `2` to cut OCR time) |
| `--max-duration-seconds N` | `7200` | Refuse videos longer than N seconds |
| `--force` | off | Override the duration cap |
| `--verbose` | off | DEBUG-level logging |

Exit codes: **0** success, **1** unhandled exception, **2** duration cap hit.

---

## Run the dashboard

```bash
uvicorn pokemon_recorder.web.server:app --reload --port 8765
```

Open http://localhost:8765 in a browser.

The dashboard binds to localhost only.  The `/api/video/{id}` endpoint
enforces a path-traversal allowlist (H1):

- Default roots: `data/raw`, `~/Movies`, `~/Videos`
- Override: `POKEMON_RECORDER_VIDEO_ROOTS=/path/one:/path/two uvicorn ...`
  (colon-separated on Unix, semicolon on Windows)

Paths outside every configured root receive **403 Forbidden**.

---

## Download the reference video

```bash
python scripts/download_reference.py BV12YowBoEnk --out data/raw
```

Options: `--cookies path/to/cookies.txt` if HD quality requires login.

---

## Run tests

Default suite (no slow tests):

```bash
pytest -q -m "not slow"
```

Accuracy gate (requires the reference video):

```bash
POKEMON_RECORDER_REFERENCE_VIDEO=data/raw/BV12YowBoEnk.mp4 pytest -q -m slow
```

The accuracy test is skipped automatically when the env var is unset or points
to a non-existent file.

---

## Re-authoring anchors after a UI patch

Anchor PNGs are stored in `src/pokemon_recorder/pipeline/_anchors/`.  They
must be (re-)authored whenever the game UI changes.

```bash
python scripts/extract_anchors.py --config scripts/anchors.toml data/raw/BV12YowBoEnk.mp4
```

This launches an interactive labeling session (~30–60 min on first run).
The tool writes PNG crops for each anchor defined in `scripts/anchors.toml`.

---

## Authoring ground-truth fixtures

Edit `tests/fixtures/expected_battle.json`.  The labeler should focus effort
on the **scored denominator** fields per consensus-plan Step 12.5:

| Field | Matching rule |
|---|---|
| `move` | Exact match after `pokedex.normalize_move` |
| `damage` | Integer equality |
| `crit` | Boolean equality |
| `miss` | Boolean equality |
| `faint` | String equality (canonical Pokemon name or `null`) |
| Roster | Set overlap: `|predicted ∩ expected| / |expected|` |

Turn alignment: primary key is `index`; secondary fallback is `(actor, move)`.

See `tests/fixtures/README.md` for the full labeling guide.

---

## Project layout

```
pokemon-recorder/
├── data/
│   ├── raw/          # Downloaded source videos
│   └── reports/      # JSON + Markdown battle reports
├── scripts/
│   ├── anchors.toml              # Anchor region config
│   ├── extract_anchors.py        # Interactive anchor authoring tool
│   └── download_reference.py     # yt-dlp download helper
├── src/pokemon_recorder/
│   ├── cli.py                    # CLI entrypoint
│   ├── scoring.py                # Accuracy scoring harness
│   ├── domain/
│   │   ├── models.py             # Pydantic domain models
│   │   └── pokedex.py            # Move normalization + Pokedex seed
│   ├── pipeline/
│   │   ├── ingest.py             # Frame sub-sampling (PyAV / OpenCV)
│   │   ├── frame_classifier.py   # Anchor-based frame classifier
│   │   ├── battle_detector.py    # State-machine battle segmenter
│   │   ├── ocr.py                # RapidOCR wrapper + crop helpers
│   │   └── turn_extractor.py     # Turn + roster extraction
│   ├── storage/
│   │   └── repository.py         # JSON + Markdown persistence
│   └── web/
│       ├── server.py             # FastAPI dashboard
│       └── static/               # index.html, app.js, style.css
└── tests/
    ├── fixtures/
    │   └── expected_battle.json  # Ground-truth stub (needs labeling)
    ├── test_pipeline_integration.py
    ├── test_web.py
    └── ...
```

---

## Known limitations

- **UI anchors not yet authored** — classifier returns OTHER until Step 5.5 is
  completed on the reference video.
- **Ground-truth fixture is a placeholder** — the ≥85 % accuracy gate will
  fail until `tests/fixtures/expected_battle.json` is manually labeled against
  BV12YowBoEnk.
- **UI_LAYOUT coordinates are placeholder values** — OCR crop regions must be
  calibrated against the actual game's 1920×1080 layout during anchor authoring.
- No live HDMI capture.
- No LLM-assisted analysis.
- Single-threaded OCR; a 60-turn battle at 30fps takes ~20 min wall-clock.
  Use `--target-fps 2` to reduce to ~10 min.

---

## Non-goals

- Live HDMI / capture-card recording.
- Multi-game support beyond Pokemon Champions.
- LLM/AI analysis of battle strategy.
- Cloud sync or multi-user auth.
- Frozen binary distribution (PyInstaller, py2app, Docker).
- GPU-accelerated OCR (deferred; would require PaddlePaddle or CUDA wheels).
