# Live QA: HP Nickname Fallback

## Status

This QA pass is blocked on a valid game capture source. No code change was made
during this pass.

## Goal

Verify in the live preview that right-side `HP Change` rows display unresolved
opponent nicknames as `nickname?`, for example `Aquamarine?`, and record any
remaining HP changes that still show only `player/slot`.

## What Was Checked

- Ran OpenCV device discovery from the project live entrypoint.
- Started `pokemon_recorder.live` in preview mode with device `0`.
- Captured a desktop screenshot for evidence.
- Stopped the live process and confirmed no live recorder process remained.
- Tried device `1`; it opened briefly, then stopped with no frames for more than
  five seconds.

## Evidence

Device discovery found:

```text
[0] 1920x1080 @ 30.0fps
[1] 1920x1080 @ 1.0fps
```

Device `0` was not the game feed. It showed a camera/room image in the live
preview, so its `Battle started` marker was a false positive caused by the wrong
source. Evidence screenshot:

![Device 0 preview](./assets/device0-preview-20260522T1448.png)

Device `1` logged:

```text
capture started: device 1 (1920x1080 @ 30.0fps)
capture failed: No frames for >5s - source disconnected or finished.
Live overlay exited with code 0 (frames=29, turns=0).
```

No valid QA session was written under
`data/reports/live-qa-hp-nickname-20260522T144504Z/`.

## Current Product Evidence

The previous replay-based verification still supports the implementation:

- Opponent nickname switch events were reconstructed for `Aquamarine` and
  `SatoruGojo`.
- Replay HP changes included three nickname-backed rows and one remaining empty
  name row.
- Single-line opponent nickname send-out such as `Raaf派出了Aquamarine` no
  longer mis-parses as a move.

This proves the state/rendering path on saved live data, but not the live capture
device path on the current hardware setup.

## Remaining Empty-Name Scenario

The known remaining empty-name case is an HP change observed before a reliable
slot name or nickname has been bound. In the replay sample, this was a
`player1/active` percent drop before a player send-out name was available.

## Next Workflow

Recommended OMX workflow when debugging can resume:

```bash
$ralph 重新跑实机 QA：先确认采集卡设备显示游戏画面，再跑 2-3 分钟，检查 HP Change 是否显示 昵称?，并保存 session/report。
```

Suggested operator checklist:

1. Open the live preview and confirm the video pane shows the Switch game, not a
   webcam or desktop camera feed.
2. If device `0` is still the webcam, try `--device 1` only after confirming it
   continuously produces frames.
3. Start from a point where opponent send-out text and later HP changes are both
   visible.
4. After stopping, inspect the newest `session.json` for:
   - `state_snapshots[].hp_changes[].nickname`
   - `state_snapshots[].hp_changes[]` where both `pokemon` and `nickname` are
     empty
   - overlay rows containing `?`

## Stop Condition For Next QA

The next QA pass is complete when there is a valid live session from the game
feed with at least one opponent nickname-backed HP change, plus a count and
example list of any remaining empty-name HP changes.
