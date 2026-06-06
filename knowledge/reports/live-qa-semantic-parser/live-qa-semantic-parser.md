# Live QA Semantic Parser

## Scope

Ran the current capture-card video for a 3.5 minute live OCR QA pass:

`/Users/txie/Downloads/宝可梦冠军排位/【宝可梦冠军】2310分轻松8连胜达成! 最强配置的雨天螳螂长耳兔  #双打对战01.mp4`

Sample window: frames 4470-10785, 421 samples at 2 OCR fps.

## Before Fix

- Raw OCR lines: 53
- Semantic events: 18
- Main parser-side misses:
  - Repeated same semantic keys were suppressed for the whole battle, so later `电光束`,
    `愤怒门牙`, `吸收了电力`, and `特攻提高了` were lost.
  - Status text was fuzzy-matched as moves: `回来` -> `回旋踢`, `变得万众瞩目了` -> `变硬`.
  - Battle state lines were unstructured: switch-in/out, faint, miss, protect posture, and tea heal.
  - OCR noise `电电电` was fuzzy-matched as `电击`.

## After Fix

- Raw OCR lines: 53
- Semantic events: 28
- Kind counts: `move_used=10`, `effect=12`, `stat_change=4`, `flinch=1`, `mega=1`
- Recovered key events:
  - Three `铝钢桥龙 -> 电光束` events at frames 5580, 8250, and 10410.
  - Two `狠辣椒 -> 愤怒门牙` events at frames 6150 and 8880.
  - Repeated `吸收了电力` and `特攻提高了` events.
  - `袋兽倒下了`, `没有击中铝钢桥龙`, `回来`, `上吧！来悲粗茶`,
    `摆出了防守的架势`, `变得万众瞩目了`, and `在攻击中守护住了自己`.

## Remaining Gaps

- Damage values are still limited by whether raw OCR captures `造成 N 伤害`.
- Tea heal currently emits two effect lines from one OCR group; acceptable for live review,
  but a future compaction pass could merge them into one richer event.
- Event kinds reuse `effect` for switch/faint/miss/protect text to avoid widening the
  public live event schema in this QA pass.

Raw QA artifact: `./data/qa-after.json`
