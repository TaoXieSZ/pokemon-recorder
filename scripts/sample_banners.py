"""Sample turn_banner + result_banner OCR tokens at specific frame indices.

Dumps raw OCR text per frame so we can extend weather/terrain/winner keyword
sets to match what the game actually renders.

Usage:
    python scripts/sample_banners.py <video_path> <out.md> [frame_ranges]

Frame ranges: comma-separated tuples ``start:end:step``, e.g.
``879:1500:60,3000:3793:90``.  If omitted, sweeps the segment-1 range
(879..3793 step 90) from the existing report.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

from pokemon_recorder.pipeline.ingest import iter_window, probe
from pokemon_recorder.pipeline.ocr import (
    OcrEngine,
    crop_result_banner,
    crop_turn_banner,
)


def parse_ranges(spec: str) -> list[tuple[int, int, int]]:
    out = []
    for chunk in spec.split(","):
        a, b, c = chunk.split(":")
        out.append((int(a), int(b), int(c)))
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    video = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    ranges = parse_ranges(sys.argv[3]) if len(sys.argv) > 3 else [(879, 3793, 90)]

    src = probe(video)
    fps = src.fps
    total_frames = int(src.duration_seconds * fps)
    print(f"Video {video} | fps={fps:.3f} | duration={src.duration_seconds:.1f}s | ~frames={total_frames}")

    targets: list[int] = []
    for a, b, step in ranges:
        targets.extend(range(a, b + 1, step))
    targets = sorted(set(targets))
    print(f"Sampling {len(targets)} frames")

    eng = OcrEngine()

    lines: list[str] = ["# Banner OCR sampling", ""]
    lines.append(f"Video: `{video}`")
    lines.append(f"FPS: {fps:.3f}  | Duration: {src.duration_seconds:.1f}s  | ~Frames: {total_frames}")
    lines.append(f"Targets: {len(targets)}")
    lines.append("")

    # Build one window covering all targets, then filter
    start_ts = min(targets) / fps
    end_ts = (max(targets) + 1) / fps
    target_set = set(targets)
    seen = 0

    for frame_idx, ts, bgr in iter_window(video, start_ts, end_ts, target_fps=None):
        if frame_idx not in target_set:
            continue
        seen += 1
        h, w = bgr.shape[:2]
        try:
            tb = crop_turn_banner(bgr)
            tb_tokens = eng.recognize(tb)
        except Exception as e:
            tb_tokens = []
            tb_err = str(e)
        else:
            tb_err = None

        try:
            rb = crop_result_banner(bgr)
            rb_tokens = eng.recognize(rb)
        except Exception as e:
            rb_tokens = []
            rb_err = str(e)
        else:
            rb_err = None

        lines.append(f"## frame {frame_idx} (t={ts:.2f}s)  [{w}x{h}]")
        lines.append("")
        lines.append("**turn_banner:**")
        if tb_err:
            lines.append(f"  ERROR: {tb_err}")
        elif not tb_tokens:
            lines.append("  (no tokens)")
        else:
            for t in tb_tokens:
                lines.append(f"  - `{t.text}`  conf={t.confidence:.2f}")
        lines.append("")
        lines.append("**result_banner:**")
        if rb_err:
            lines.append(f"  ERROR: {rb_err}")
        elif not rb_tokens:
            lines.append("  (no tokens)")
        else:
            for t in rb_tokens:
                lines.append(f"  - `{t.text}`  conf={t.confidence:.2f}")
        lines.append("")
        if seen % 5 == 0:
            print(f"  ...{seen}/{len(targets)} sampled")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}  ({seen} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
