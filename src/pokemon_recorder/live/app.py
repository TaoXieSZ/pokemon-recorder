"""Wires capture → StreamingTurnExtractor → ReplayOverlay (v0 complete).

Capture thread reads frames from the device or source file. A worker
``QThread`` runs ``StreamingTurnExtractor`` (single-threaded OcrEngine
stays on this worker). The PyQt6 ``ReplayOverlay`` floating window
subscribes to the worker's signals and renders incrementally.
"""

from __future__ import annotations

import argparse
import logging
import signal
import time

from pokemon_recorder.live.capture import CaptureSource, CaptureThread

log = logging.getLogger(__name__)


def _parse_overlay_pos(raw: str | None) -> tuple[int, int, int, int] | None:
    if not raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--overlay-pos expects 'X,Y,W,H', got {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))


def run_live(args: argparse.Namespace) -> int:
    from PyQt6.QtCore import Qt, QThread, QTimer
    from PyQt6.QtWidgets import QApplication

    from pokemon_recorder.live.overlay import ReplayOverlay
    from pokemon_recorder.live.stream_ocr import StreamingTurnExtractor

    app = QApplication.instance() or QApplication([])
    overlay_pos = _parse_overlay_pos(args.overlay_pos)

    source = CaptureSource(
        device_index=args.device,
        source_file=args.source_file,
        start_seconds=getattr(args, "start_seconds", 0.0),
    )
    # Cap capture-side emission at the OCR rate (with a small headroom in
    # case OCR briefly outpaces the cap and would otherwise starve).  This
    # keeps the cross-thread queue from accumulating 6 MB BGR ndarrays at
    # source-native fps.
    capture = CaptureThread(source, emit_fps=max(args.target_fps, args.ocr_fps))

    ocr_thread = QThread()
    ocr_thread.setObjectName("StreamingOCR")
    ocr = StreamingTurnExtractor(ocr_fps=args.ocr_fps)
    ocr.bind_source(capture.take_latest)
    ocr.moveToThread(ocr_thread)

    overlay = ReplayOverlay(default_size=overlay_pos)
    overlay.connect_streamer(ocr)
    overlay.show()

    counter = {"frames": 0, "turns": 0, "t0": time.monotonic()}

    def _on_frame(idx: int, ts: float) -> None:
        counter["frames"] += 1
        if args.debug_cadence and counter["frames"] % 60 == 0:
            elapsed = time.monotonic() - counter["t0"]
            log.info(
                "cap_frames=%d turns=%d wall=%.1fs",
                counter["frames"], counter["turns"], elapsed,
            )

    def _on_turn(_payload: dict) -> None:
        counter["turns"] += 1

    def _on_capture_started(desc: str) -> None:
        log.info("capture started: %s", desc)

    def _on_capture_failed(reason: str) -> None:
        log.error("capture failed: %s", reason)
        capture.quit()
        ocr_thread.quit()
        app.quit()

    capture.captureStarted.connect(_on_capture_started)
    capture.captureFailed.connect(_on_capture_failed)
    capture.frameReady.connect(_on_frame)
    capture.frameReady.connect(ocr.process_frame, Qt.ConnectionType.QueuedConnection)
    ocr.turnReady.connect(_on_turn)
    capture.finished.connect(ocr_thread.quit)
    capture.finished.connect(app.quit)

    signal.signal(
        signal.SIGINT,
        lambda *_: (capture.stop(), ocr_thread.quit(), app.quit()),
    )
    sigint_pump = QTimer()
    sigint_pump.start(200)
    sigint_pump.timeout.connect(lambda: None)

    ocr_thread.start()
    capture.start()
    rc = app.exec()

    if capture.isRunning():
        capture.stop()
        capture.wait(2000)
    if ocr_thread.isRunning():
        ocr_thread.quit()
        ocr_thread.wait(2000)

    log.info(
        "Live overlay exited with code %d (frames=%d, turns=%d).",
        rc, counter["frames"], counter["turns"],
    )
    return rc
