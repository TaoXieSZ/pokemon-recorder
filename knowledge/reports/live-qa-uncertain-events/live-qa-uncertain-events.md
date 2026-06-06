# Live QA: Uncertain Semantic Events

## Run Evidence

- Source video segment: current video, `--start-seconds 760`, stopped manually after a wall-timed QA pass.
- Run command: `python -m pokemon_recorder.live --source-file <current-video> --preview --start-seconds 760 --ocr-fps 2 --target-fps 2 --preview-fps 15`
- Live session: `20260518T143504Z-frames-23730-ts-791p0`
- Transcript: `data/transcript.md`
- Session JSON: `data/session.json`
- Semantic events after parser/context fix: 68 total; 1 uncertain, 1 suppressed from live UI.
- Raw OCR lines: 165.
- Event kinds after parser fix: {'mega': 2, 'move_used': 21, 'stat_change': 10, 'effect': 35}.
- Note: `end_timestamp` is null because the QA run was interrupted with SIGINT to force a normal transcript save; the app reported a clean shutdown with `frames=5797, turns=28`.

## Remaining Uncertain Events

1. `1364.5s` frame `40935`: stat_change; effect=速度降低了
   Raw: `对手的の的 / 速度降低了`
   Decision: hidden from live UI because the nearby HP state has no confident name OCR (`0.58` bar-estimate only), so actor inference would be unsafe.

## Fixed / Handled Regression Samples

- `广域防守的保护` now parses as `effect`, not actorless `move_used 广域防守`.
- `吹起了顺风` and `对手的顺风停止了` now parse as side-condition `effect`, not actorless `move_used 顺风`.
- Multi-line noisy `上吧 / 巨钳螳螂 / 炽焰咆哮虎 / 上吧！目` no longer emits bare `上吧` or short-fragment actor events.
- `对手的の的 / 速度降低了` is now suppressed from the live UI unless a nearby opponent HP state has one confidently named actor.

## Original Misrecognition List

| Priority | Symptom | Evidence | Likely Cause | Recommended Fix |
| --- | --- | --- | --- | --- |
| P1 | Field/protection text becomes an actorless move. | `854.0s` good `大嘴鸥 -> 广域防守`, then `859.0s` uncertain `move_used 广域防守` from raw `广域防守的保护`. | `_looks_like_move_name` accepts move names embedded in result/effect text. | Treat suffixes like `的保护` as effect text, not a new move; suppress if same move was just emitted. |
| P1 | Tailwind end text becomes an actorless move. | `1181.0s` uncertain `move_used 顺风` from raw `对手的顺风停止了`. | Side-condition lifecycle text is not in the non-move/effect marker set. | Add `停止了` / `吹起了顺风` side-condition parsing; represent as effect/weather-style event. |
| P1 | Multi-line switch text emits a bare uncertain `上吧`. | `2034.5s` raw `上吧 / 巨钳螳螂 / 炽焰咆哮虎 / 上吧！目` emits `effect 上吧 (uncertain)` and weird `喵头目 上吧！目`. | OCR split multiple switch labels; short fragment `目` fuzzy-normalizes too aggressively. | Ignore bare `上吧` when grouped with fuller switch lines; require stronger actor confidence for 1-character suffix fragments. |
| P2 | Corrupted subject stat change stayed uncertain. | `1364.5s` raw `对手的の的 / 速度降低了` remains stored as uncertain; the live UI suppresses it because the same-frame opponent state has only a low-confidence bar estimate. | Subject OCR is corrupted, and the apparent HP-state name can be stale after a switch/faint. | Hide from UI unless side prefix plus a single high-confidence visible actor make the inference unambiguous. |

## Good Cases Kept

- `上吧！来悲粗茶`, `上吧！长耳兔`, and `上吧！巨钳螳螂` parsed as switch/effect events with actors.
- Actual moves `大嘴鸥 -> 广域防守` and `烈箭鹰 -> 顺风` parsed correctly before their follow-up side-effect text.

## Follow-up Plan

1. P1 parser fixes are covered by regression tests in `tests/test_live_semantic.py`.
2. P2 contextual stat-change handling is covered by session and overlay tests: confident names can resolve; low-confidence/stale names stay hidden instead of producing fake actors.
