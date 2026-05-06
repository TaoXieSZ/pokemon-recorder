"""Anchor authoring tool — Step 5.5 manual prerequisite.

Two modes:

* **Interactive** — open a window, scrub through the video with keyboard,
  drag rectangles around UI regions, label them.  Saves grayscale PNGs to
  ``src/pokemon_recorder/pipeline/_anchors/<label>.png`` AND appends each
  capture as an ``[[anchors]]`` entry in ``scripts/anchors.toml`` for
  reproducible re-extraction.
* **Config** — read an existing ``scripts/anchors.toml`` and re-extract
  every anchor PNG from the video.  Use this after editing the toml
  manually or to re-author after a UI patch.

Usage::

    # Interactive
    python scripts/extract_anchors.py --interactive <video_path>

    # Config (after toml is populated)
    python scripts/extract_anchors.py --config scripts/anchors.toml <video_path>

Required anchor labels (consumed by ``frame_classifier.py``):

* ``hp_bar_player1`` — top-active HP bar, left side
* ``hp_bar_player2`` — top-active HP bar, right side
* ``turn_banner`` — move-announcement banner
* ``move_panel_edge`` — bottom-right move-selection panel edge
* ``team_preview_lineup`` — TEAM_PREVIEW screen indicator
* ``result_win`` — winning result banner
* ``result_lose`` — losing result banner

Doubles additions (optional but recommended):

* ``hp_bar_player1_ally`` / ``hp_bar_player2_ally`` — second active slot
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

REQUIRED_LABELS = (
    "hp_bar_player1",
    "hp_bar_player2",
    "turn_banner",
    "move_panel_edge",
    "team_preview_lineup",
    "result_win",
    "result_lose",
)
OPTIONAL_LABELS = (
    "hp_bar_player1_ally",
    "hp_bar_player2_ally",
    "pokemon_name_player1_active",
    "pokemon_name_player1_ally",
    "pokemon_name_player2_active",
    "pokemon_name_player2_ally",
)
ALL_LABELS = REQUIRED_LABELS + OPTIONAL_LABELS

WINDOW_NAME = "anchor authoring — pokemon-recorder"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _anchors_dir() -> Path:
    d = _project_root() / "src" / "pokemon_recorder" / "pipeline" / "_anchors"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# Config (non-interactive) mode
# ---------------------------------------------------------------------------


def _run_config(config_path: Path, video_path: Path) -> None:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]

    import cv2

    from pokemon_recorder.pipeline.ingest import iter_window, probe

    log = logging.getLogger(__name__)

    try:
        fps = probe(video_path).fps
    except Exception as exc:
        log.warning("probe() failed (%s); falling back to 30.0 fps", exc)
        fps = 30.0

    with open(config_path, "rb") as fh:
        config = tomllib.load(fh)

    anchors = config.get("anchors", [])
    if not anchors:
        print("No [[anchors]] entries in config — nothing to do.")
        return

    out_dir = _anchors_dir()
    saved = 0
    for entry in anchors:
        label = entry["label"]
        frame_index = entry["frame_index"]
        x, y, w, h = entry["bbox"]

        ts = frame_index / fps
        frames = list(iter_window(video_path, max(0.0, ts - 0.05), ts + 0.05))
        if not frames:
            print(f"WARN: no frames near index {frame_index} for label '{label}'")
            continue

        _fi, _ts, bgr = min(frames, key=lambda t: abs(t[0] - frame_index))
        crop = _safe_crop(bgr, x, y, w, h)
        if crop.size == 0:
            print(f"WARN: empty crop for '{label}' at frame {frame_index}")
            continue

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        out_path = out_dir / f"{label}.png"
        cv2.imwrite(str(out_path), gray)
        print(f"Saved anchor: {out_path}")
        saved += 1

    print(f"Done — wrote {saved}/{len(anchors)} anchor PNGs.")


# ---------------------------------------------------------------------------
# Interactive mode
# ---------------------------------------------------------------------------


def _safe_crop(bgr, x: int, y: int, w: int, h: int):
    """Clip (x, y, w, h) to frame bounds and return the cropped sub-array."""
    fh, fw = bgr.shape[:2]
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(fw, int(x) + int(w))
    y2 = min(fh, int(y) + int(h))
    if x2 <= x1 or y2 <= y1:
        return bgr[0:0, 0:0]
    return bgr[y1:y2, x1:x2]


def _draw_hud(frame, idx: int, total: int, ts: float, completed: dict, pending: list) -> None:
    """Mutate *frame* in-place with a top-bar HUD."""
    import cv2

    fh, fw = frame.shape[:2]

    # Translucent dark strip at the top (drawn via overlay blend)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, 60), (0, 0, 0), thickness=-1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    line1 = f"frame {idx}/{total - 1}  t={ts:6.1f}s   captured: {len(completed)}/{len(ALL_LABELS)}"
    next_hint = pending[0] if pending else "(all required captured)"
    line2 = f"[s]elect ROI  [n]ext +1s  [p]rev -1s  [f]+30s  [b]-30s  [g]oto frame  [q]uit   next: {next_hint}"

    cv2.putText(frame, line1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, line2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def _prompt_label(default_hint: str | None) -> str | None:
    """Prompt for a label on the terminal.  Returns None on empty input."""
    print()
    print("=" * 60)
    if default_hint:
        print(f"Pending labels: {default_hint}")
    print("Enter the label for this ROI.")
    print("  - Press <Enter> with empty input to cancel this capture.")
    print(f"  - Standard names: {', '.join(ALL_LABELS)}")
    print("=" * 60)
    try:
        raw = input("label> ").strip()
    except EOFError:
        return None
    return raw or None


def _prompt_frame_index(current: int, total: int) -> int | None:
    print(f"\nCurrent frame: {current}, total: {total}.")
    print("Enter target frame index (integer), or blank to cancel.")
    try:
        raw = input("frame> ").strip()
    except EOFError:
        return None
    if not raw:
        return None
    try:
        return max(0, min(total - 1, int(raw)))
    except ValueError:
        print("Not an integer — keeping current frame.")
        return None


def _append_to_toml(config_path: Path, label: str, frame_index: int, bbox: tuple[int, int, int, int]) -> None:
    """Append a single ``[[anchors]]`` entry to *config_path* (idempotent header)."""
    config_path.parent.mkdir(parents=True, exist_ok=True)

    is_new = not config_path.exists()
    if is_new:
        header = (
            "# anchors.toml — produced by scripts/extract_anchors.py --interactive.\n"
            "# Each [[anchors]] entry is the source of truth for one anchor PNG.\n"
            "# Run `python scripts/extract_anchors.py --config scripts/anchors.toml <video>`\n"
            "# after editing this file to regenerate the PNGs.\n\n"
        )
    else:
        header = ""

    x, y, w, h = bbox
    block = (
        f"\n# Captured {datetime.now().isoformat(timespec='seconds')}\n"
        "[[anchors]]\n"
        f'label = "{label}"\n'
        f"frame_index = {frame_index}\n"
        f"bbox = [{x}, {y}, {w}, {h}]\n"
    )

    with open(config_path, "a", encoding="utf-8") as fh:
        if is_new:
            fh.write(header)
        fh.write(block)


def _save_anchor_png(bgr, bbox: tuple[int, int, int, int], label: str) -> Path:
    import cv2

    crop = _safe_crop(bgr, *bbox)
    if crop.size == 0:
        raise ValueError(f"empty crop for label '{label}' bbox={bbox}")
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    out_path = _anchors_dir() / f"{label}.png"
    cv2.imwrite(str(out_path), gray)
    return out_path


def _seek_read(cap, frame_index: int):
    """Seek *cap* to frame_index and return the BGR frame, or None on failure."""
    cap.set(__import__("cv2").CAP_PROP_POS_FRAMES, max(0, frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def _run_interactive(video_path: Path, config_path: Path) -> int:
    import cv2

    log = logging.getLogger(__name__)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: could not open video: {video_path}", file=sys.stderr)
        return 1

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if total <= 0:
        print("ERROR: video reports zero frames; cannot scrub.", file=sys.stderr)
        return 1

    print(f"Video: {video_path.name} | total frames: {total} | fps: {fps:.2f}")
    print(
        "Tip: required anchors are " + ", ".join(REQUIRED_LABELS) + ".\n"
        "Find a representative frame for each, press 's' to select the bbox, then enter the label."
    )
    print("Press 'h' or '?' in the window to re-show controls.\n")

    completed: dict[str, tuple[int, tuple[int, int, int, int]]] = {}
    idx = 0
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    step_small = max(1, int(round(fps)))         # +/- 1 second
    step_big = max(1, int(round(fps * 30.0)))    # +/- 30 seconds

    last_loaded_idx = -1
    frame_cache = None

    try:
        while True:
            if idx != last_loaded_idx or frame_cache is None:
                bgr = _seek_read(cap, idx)
                if bgr is None:
                    log.warning("Could not read frame %d; clamping.", idx)
                    idx = max(0, min(total - 1, idx))
                    continue
                frame_cache = bgr
                last_loaded_idx = idx

            display = frame_cache.copy()
            pending = [lbl for lbl in ALL_LABELS if lbl not in completed]
            ts = idx / max(fps, 1e-6)
            _draw_hud(display, idx, total, ts, completed, pending)
            cv2.imshow(WINDOW_NAME, display)

            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):  # q / ESC
                break
            elif key in (ord("n"), ord(" ")):
                idx = min(total - 1, idx + step_small)
            elif key == ord("p"):
                idx = max(0, idx - step_small)
            elif key == ord("f"):
                idx = min(total - 1, idx + step_big)
            elif key == ord("b"):
                idx = max(0, idx - step_big)
            elif key == ord("g"):
                target = _prompt_frame_index(idx, total)
                if target is not None:
                    idx = target
            elif key == ord("s"):
                # cv2.selectROI is modal; user drags a rectangle and presses Enter/Space.
                bbox = cv2.selectROI(WINDOW_NAME, frame_cache, showCrosshair=True, fromCenter=False)
                cv2.destroyWindow("ROI selector")  # selectROI sometimes spawns a child window
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)  # ensure main window survives
                x, y, w, h = (int(v) for v in bbox)
                if w <= 0 or h <= 0:
                    print("Empty ROI — skipped.")
                    continue
                hint = ", ".join(pending) if pending else "(all required already captured; you can re-capture)"
                label = _prompt_label(hint)
                if not label:
                    print("Capture cancelled (no label).")
                    continue
                try:
                    out_path = _save_anchor_png(frame_cache, (x, y, w, h), label)
                except ValueError as exc:
                    print(f"Save failed: {exc}")
                    continue
                _append_to_toml(config_path, label, idx, (x, y, w, h))
                completed[label] = (idx, (x, y, w, h))
                print(f"OK '{label}' at frame {idx} bbox=({x},{y},{w},{h})  ->  {out_path.relative_to(_project_root())}")
                if not [lbl for lbl in REQUIRED_LABELS if lbl not in completed]:
                    print("\nAll required anchors captured. Press 'q' to quit, or keep capturing optional ones.")
            elif key in (ord("h"), ord("?")):
                print(
                    "\nControls:"
                    "\n  s        select ROI on current frame"
                    "\n  n/space  next +1s"
                    "\n  p        prev -1s"
                    "\n  f        +30s"
                    "\n  b        -30s"
                    "\n  g        goto frame index (terminal prompt)"
                    "\n  q/ESC    quit"
                    "\n  h/?      show this help"
                )
            else:
                # ignore other keys
                pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not completed:
        print("No anchors captured. Run again to author at least the required set.")
        return 0

    print(f"\nCaptured {len(completed)} anchor(s):")
    for lbl, (frame_i, bbox) in sorted(completed.items()):
        print(f"  {lbl:30s} frame={frame_i:6d} bbox={bbox}")

    missing = [lbl for lbl in REQUIRED_LABELS if lbl not in completed]
    if missing:
        print(f"\nWARNING: still missing required anchors: {', '.join(missing)}")
        print("Re-run --interactive to capture the rest. Frame classifier returns OTHER for missing anchors.")
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="Extract anchor PNGs from a video (Step 5.5 — manual prerequisite)."
    )
    parser.add_argument("video_path", help="Path to the source video file.")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive anchor authoring mode (opens a window).",
    )
    parser.add_argument(
        "--config",
        metavar="TOML",
        default=str(Path(__file__).parent / "anchors.toml"),
        help="Path to anchors.toml. In interactive mode, captures are appended here. "
        "Default: scripts/anchors.toml.",
    )
    args = parser.parse_args()

    video_path = Path(args.video_path).expanduser()
    if not video_path.exists():
        parser.error(f"Video file not found: {video_path}")

    config_path = Path(args.config).expanduser()

    if args.interactive:
        return _run_interactive(video_path, config_path)

    if not config_path.exists():
        parser.error(f"Config file not found: {config_path}")
    _run_config(config_path, video_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
