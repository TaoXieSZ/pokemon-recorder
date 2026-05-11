"""Streaming wrapper around the offline turn-extraction pipeline.

Reuses every piece that already works offline:

* ``OcrEngine`` (rapidocr / coreml-rec singleton)
* ``frame_classifier.classify`` (BATTLE_TURN gate)
* ``_extract_turn_from_dense_frames`` (per-window OCR + classification)

Frames arrive on the capture thread's ``frameReady`` signal at the
source's native fps; this worker sub-samples them to ``ocr_fps``, gates
on ``BATTLE_TURN``, and flushes a ``Turn`` every 2 seconds (matching the
offline ``_WINDOW_SECONDS``).

Lives in its own ``QThread`` via ``moveToThread`` so the offline OCR
singleton stays single-threaded — capture never touches it.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from pokemon_recorder.pipeline.frame_classifier import classify
from pokemon_recorder.pipeline.ocr import OcrEngine
from pokemon_recorder.pipeline.turn_extractor import (
    _WINDOW_SECONDS,
    _extract_turn_from_dense_frames,
)

log = logging.getLogger(__name__)

# After this many consecutive BATTLE_RESULT frames we consider the battle
# concluded.  Three frames at 2 fps = 1.5 s, plenty for a stable result
# screen but short enough to feel responsive in the overlay.
_BATTLE_END_RUN = 3


class StreamingTurnExtractor(QObject):
    """Per-frame consumer that emits Turn dicts when a 2 s window completes."""

    turnReady = pyqtSignal(object)         # Turn.model_dump() dict
    battleStarted = pyqtSignal(int, float)  # (frame_index, ts) of first BATTLE_TURN
    battleEnded = pyqtSignal(int, float)    # (frame_index, ts) of confirmed BATTLE_RESULT
    statusChanged = pyqtSignal(str)         # human-readable status for the overlay header

    def __init__(self, ocr_fps: float = 2.0) -> None:
        super().__init__()
        if ocr_fps < 1.0:
            raise ValueError("ocr_fps must be at least 1.0")
        self._ocr_period = 1.0 / float(ocr_fps)
        self._ocr_engine: OcrEngine | None = None  # lazy — only on the worker thread
        self._actor_min_frames = 1 if ocr_fps < 2.0 else 2

        # Rolling window of (frame_idx, ts, bgr) frames sampled at ocr_fps.
        # Only frames classified BATTLE_TURN are retained; non-battle frames
        # advance the state machine but do not enter the OCR window.
        self._dense_buffer: list[tuple[int, float, np.ndarray]] = []
        self._window_start_ts: float | None = None
        self._next_sample_ts = 0.0

        # Battle state machine
        self._battle_active = False
        self._result_run = 0
        self._turn_index = 0

        # When wired to a CaptureThread, app.py sets this to its
        # ``take_latest`` bound method so process_frame can pull the
        # freshest BGR from the latest-frame slot rather than receiving it
        # through Qt's event queue.  Direct test callers leave it None and
        # pass bgr in explicitly.
        self._source_take_latest: object = None

    def bind_source(self, take_latest: object) -> None:
        """Provide the capture thread's ``take_latest`` callable."""
        self._source_take_latest = take_latest

    def _ensure_ocr(self) -> OcrEngine:
        # OcrEngine is a process-wide singleton; the first call from this
        # worker thread is what binds RapidOCR/CoreML to this thread.
        if self._ocr_engine is None:
            self._ocr_engine = OcrEngine()
        return self._ocr_engine

    # ------------------------------------------------------------------
    # Slot — connected via Qt.QueuedConnection from CaptureThread
    # ------------------------------------------------------------------

    def process_frame(self, idx: int, ts: float, bgr: np.ndarray | None = None) -> None:
        """Slot called when a new capture frame is available.

        Two call shapes are supported:

        * ``process_frame(idx, ts, bgr)`` — direct mode used by tests that
          construct synthetic frames in-process.
        * ``process_frame(idx, ts)`` — Qt signal mode where the bgr lives
          in the capture thread's ``take_latest()`` slot. The OCR worker
          fetches it via ``self._source_take_latest`` set by ``app.py``.
          If a fresher frame has overwritten the slot since this signal
          was queued, we transparently use that newer one.
        """
        if bgr is None:
            if self._source_take_latest is None:
                return
            latest = self._source_take_latest()
            if latest is None:
                return
            idx, ts, bgr = latest

        # Sub-sample to ocr_fps.  We use ts (which the CaptureSource already
        # derives from CAP_PROP_POS_MSEC or wall clock) so source-file mode
        # and live mode share the same sampling math.
        if ts < self._next_sample_ts:
            return
        self._next_sample_ts = ts + self._ocr_period

        cls, _conf = classify(bgr)

        if cls == "BATTLE_TURN":
            if not self._battle_active:
                self._battle_active = True
                self._turn_index = 0
                self._window_start_ts = ts
                self._dense_buffer = []
                self.battleStarted.emit(idx, ts)
                self.statusChanged.emit("Battle in progress")
            self._result_run = 0
            self._dense_buffer.append((idx, ts, bgr))
            self._maybe_flush_window(ts)
            return

        if cls == "BATTLE_RESULT" and self._battle_active:
            self._result_run += 1
            if self._result_run >= _BATTLE_END_RUN:
                # Flush any remaining dense frames as a final turn so the
                # last move before KO is not lost.
                self._flush_window(force=True)
                self._battle_active = False
                self._result_run = 0
                self.battleEnded.emit(idx, ts)
                self.statusChanged.emit("Battle ended")
            return

        # OTHER / IDLE / TEAM_PREVIEW — reset result run; do not feed OCR.
        self._result_run = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _maybe_flush_window(self, current_ts: float) -> None:
        if self._window_start_ts is None:
            return
        if current_ts - self._window_start_ts >= _WINDOW_SECONDS:
            self._flush_window(force=False)

    def _flush_window(self, *, force: bool) -> None:
        if not self._dense_buffer:
            return
        dense = list(self._dense_buffer)
        window_frames = [(fi, ts) for fi, ts, _ in dense]
        try:
            turn = _extract_turn_from_dense_frames(
                turn_index=self._turn_index,
                window_frames=window_frames,
                dense_frames=dense,
                ocr_engine=self._ensure_ocr(),
                actor_min_frames=self._actor_min_frames,
            )
        except Exception:  # noqa: BLE001
            log.exception("OCR window flush failed (turn_index=%d)", self._turn_index)
            self._reset_window()
            return

        if turn is not None:
            payload: dict[str, Any] = turn.model_dump()
            self.turnReady.emit(payload)
            self._turn_index += 1

        self._reset_window()

    def _reset_window(self) -> None:
        self._dense_buffer = []
        if self._battle_active:
            # Start the next 2 s window at the current point in time so
            # successive flushes do not drift relative to wall clock.
            last_ts = self._window_start_ts or 0.0
            self._window_start_ts = last_ts + _WINDOW_SECONDS
        else:
            self._window_start_ts = None
