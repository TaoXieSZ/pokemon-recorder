"""CLI entrypoint for the real-time capture-card overlay.

Usage::

    python -m pokemon_recorder.live --list-devices
    python -m pokemon_recorder.live --device 1 --anchor-profile live-1080p
    python -m pokemon_recorder.live --source-file path/to/clip.mp4   # offline test

Exit codes:
    0  clean shutdown
    1  unhandled exception or fatal capture failure
    2  no devices found / device index invalid
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pokemon-recorder-live",
        description="Real-time capture-card overlay (macOS).",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--device",
        type=int,
        default=None,
        metavar="INDEX",
        help="AVCaptureDevice index (run --list-devices first to find it).",
    )
    src.add_argument(
        "--source-file",
        type=Path,
        default=None,
        metavar="PATH",
        help="Replay an mp4 instead of opening a device — for offline testing "
        "of the live OCR + overlay path.",
    )
    p.add_argument(
        "--list-devices",
        action="store_true",
        help="Enumerate cv2-visible video devices and exit.",
    )
    p.add_argument(
        "--anchor-profile",
        default=None,
        metavar="NAME",
        help="Sets POKEMON_RECORDER_ANCHORS_PROFILE for this run "
        "(e.g. live-1080p). Convenience wrapper around the existing env var.",
    )
    p.add_argument(
        "--ocr-fps",
        type=float,
        default=2.0,
        metavar="FPS",
        help="Streaming OCR sample rate (default 2.0). Same recall budget as "
        "offline --ocr-dense-fps; values below 1.0 are rejected.",
    )
    p.add_argument(
        "--target-fps",
        type=float,
        default=2.0,
        metavar="FPS",
        help="Frame-classifier sample rate (default 2.0).",
    )
    p.add_argument(
        "--start-seconds",
        type=float,
        default=0.0,
        metavar="SECS",
        help="Source-file only: seek to this timestamp before streaming. "
        "Useful for jumping past intros/menus to a known battle window.",
    )
    p.add_argument(
        "--overlay-pos",
        default=None,
        metavar="X,Y,W,H",
        help="Floating overlay position+size in pixels (default top-right of "
        "primary screen, 360x640).",
    )
    p.add_argument(
        "--debug-cadence",
        action="store_true",
        help="Print per-second tick counts (capture / classify / OCR) to "
        "stderr so latency budget can be verified.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="DEBUG-level logging.",
    )
    return p


def _list_devices() -> int:
    """Print every cv2-visible video device. Returns process exit code."""
    try:
        import cv2
    except ImportError:
        log.error("opencv-python not installed.")
        return 1

    found: list[tuple[int, str]] = []
    for idx in range(8):  # macOS rarely exposes more than a handful of video devices
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        # Resolution probe — gives the user something concrete to disambiguate by.
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        found.append((idx, f"{w}x{h} @ {fps:.1f}fps"))
        cap.release()

    if not found:
        print("No video devices found via OpenCV.", file=sys.stderr)
        print(
            "On macOS, also grant Camera permission to your terminal/IDE: "
            "System Settings → Privacy → Camera.",
            file=sys.stderr,
        )
        return 2

    print(f"Found {len(found)} video device(s):")
    for idx, info in found:
        print(f"  [{idx}] {info}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.anchor_profile:
        os.environ["POKEMON_RECORDER_ANCHORS_PROFILE"] = args.anchor_profile
        log.info("Anchor profile: %s", args.anchor_profile)

    if args.list_devices:
        return _list_devices()

    if args.ocr_fps < 1.0:
        log.error("--ocr-fps must be at least 1.0.")
        return 1

    if args.device is None and args.source_file is None:
        log.error(
            "No source: pass --device <index> for capture card or "
            "--source-file <path> for offline replay. Use --list-devices to "
            "discover devices."
        )
        return 2

    # Late imports — keep --list-devices fast and avoid pulling PyQt6 when
    # the user is just inspecting devices.
    try:
        from pokemon_recorder.live.app import run_live
    except ImportError as exc:
        log.error(
            "Live overlay deps missing (%s). Install with: pip install -e .[live]",
            exc,
        )
        return 1

    try:
        return run_live(args)
    except KeyboardInterrupt:
        log.info("Interrupted, shutting down.")
        return 0
    except Exception:
        log.exception("Unhandled exception in live overlay.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
