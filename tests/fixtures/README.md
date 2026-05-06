# tests/fixtures/

## expected_battle.json

This is a **placeholder** ground-truth fixture.

The real production fixture must be authored manually against the reference
video `BV12YowBoEnk` (per consensus-plan Step 12.5).  That labeling pass is
estimated at 1–2 hours.

### How to author the real fixture

1. Download the reference video:
   ```
   python scripts/download_reference.py BV12YowBoEnk --out data/raw
   ```
2. Run the pipeline to produce an initial JSON output:
   ```
   python -m pokemon_recorder data/raw/BV12YowBoEnk.mp4 --out data/reports
   ```
3. Open the produced JSON alongside the video in the dashboard:
   ```
   uvicorn pokemon_recorder.web.server:app --reload --port 8765
   ```
4. Review each turn frame-by-frame in the video player and fill in the correct
   values in `tests/fixtures/expected_battle.json`.

### Matching rules (scored denominator)

The accuracy gate in `tests/test_pipeline_integration.py::test_pipeline_accuracy_gate`
scores the following fields per turn against the ground truth:

| Field | Rule |
|---|---|
| `move` | Exact match after `pokedex.normalize_move` (lowercased, stripped) |
| `damage` | Integer equality |
| `crit` | Boolean equality |
| `miss` | Boolean equality |
| `faint` | String equality (canonical Pokemon name, or `null`) |

Per-team roster scoring uses **set overlap**: the number of predicted Pokemon
names that appear in the expected 6-member roster, divided by 6.

Turn alignment uses turn `index` as the primary key; secondary alignment falls
back to `(actor, move)` pair matching if index lookup fails.

Only fields present in the expected fixture are scored (missing fields are
skipped).  This allows partial labeling — e.g., labeling only moves and
damage first, then adding crit/miss/faint in a second pass.
