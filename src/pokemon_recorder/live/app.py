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

    from pokemon_recorder.live.overlay import CapturePreviewWindow, ReplayOverlay
    from pokemon_recorder.live.session import LiveSessionRecorder
    from pokemon_recorder.live.state import LiveBattleStateReducer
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
    capture = CaptureThread(
        source,
        emit_fps=max(args.target_fps, args.ocr_fps),
        preview_fps=args.preview_fps if args.preview else 0.0,
    )

    ocr_thread = QThread()
    ocr_thread.setObjectName("StreamingOCR")
    ocr = StreamingTurnExtractor(ocr_fps=args.ocr_fps)
    ocr.bind_source(capture.take_latest)
    ocr.moveToThread(ocr_thread)
    session_recorder = LiveSessionRecorder(getattr(args, "live_report_dir", "data/reports/live"))
    state_reducer = LiveBattleStateReducer()

    overlay = (
        CapturePreviewWindow(default_size=overlay_pos)
        if args.preview
        else ReplayOverlay(default_size=overlay_pos)
    )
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
        session_recorder.add_turn(_payload)

    def _on_raw_text(payload: dict) -> None:
        session_recorder.add_raw_text(payload)

    def _on_semantic_event(payload: dict) -> None:
        session_recorder.add_semantic_event(payload)
        link = state_reducer.add_semantic_event(payload)
        if link is not None:
            session_recorder.add_damage_link(link.as_payload())

    def _on_battle_started(frame_index: int, ts: float) -> None:
        saved = session_recorder.start_battle(frame_index, ts)
        state_reducer.reset()
        if saved is not None:
            log.info("saved previous live battle transcript: %s", saved)

    def _on_battle_ended(frame_index: int, ts: float) -> None:
        saved = session_recorder.end_battle(frame_index, ts)
        state_reducer.reset()
        if saved is not None:
            log.info("saved live battle transcript: %s", saved)

    def _on_hp_batch(payload: dict) -> None:
        observations = [dict(item) for item in payload.get("observations", []) or []]
        for observation in observations:
            session_recorder.add_hp_observation(observation)
        snapshot = state_reducer.add_hp_observations(observations)
        session_recorder.add_state_snapshot(snapshot.as_payload())
        overlay.on_state_snapshot(snapshot.as_payload())

    def _on_capture_started(desc: str) -> None:
        log.info("capture started: %s", desc)

    def _on_capture_failed(reason: str) -> None:
        log.error("capture failed: %s", reason)
        capture.quit()
        ocr_thread.quit()
        app.quit()

    capture.captureStarted.connect(_on_capture_started)
    capture.captureFailed.connect(_on_capture_failed)
    if args.preview:
        capture.previewFrameReady.connect(overlay.update_preview_frame)
    capture.frameReady.connect(_on_frame)
    capture.frameReady.connect(ocr.process_frame, Qt.ConnectionType.QueuedConnection)
    ocr.turnReady.connect(_on_turn)
    ocr.rawTextReady.connect(_on_raw_text)
    ocr.semanticEventReady.connect(_on_semantic_event)
    ocr.hpObservationBatchReady.connect(_on_hp_batch)
    ocr.battleStarted.connect(_on_battle_started)
    ocr.battleEnded.connect(_on_battle_ended)
    overlay.connect_streamer(ocr)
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
    saved = session_recorder.save_current(clear=True)
    if saved is not None:
        log.info("saved live battle transcript on shutdown: %s", saved)

    log.info(
        "Live overlay exited with code %d (frames=%d, turns=%d).",
        rc, counter["frames"], counter["turns"],
    )
    return rc
