"""Capture source + Qt thread emitting frames at native fps.

Two source modes share the same interface:

* ``CaptureSource(device_index=N)`` opens an AVCaptureDevice via
  ``cv2.VideoCapture(N)``. Used for real capture-card runs.
* ``CaptureSource(source_file=Path(...))`` opens an mp4 instead. Used by
  ``--source-file`` for offline reproduction of the live OCR + overlay
  path against pre-recorded clips.

The Qt thread sits on top and emits ``frameReady(int, float, ndarray)``;
downstream consumers (StreamingTurnExtractor) attach to the signal and
sample at their own cadence — capture itself runs as fast as the source
allows.

PyQt6 is imported only here, so anything that does not need the live
overlay (offline CLI, batch tests) does not need PyQt6 installed.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import QMutex, QThread, pyqtSignal

log = logging.getLogger(__name__)

# Read watchdog: if cv2.VideoCapture.read() returns nothing for this long, we
# treat the source as gone (capture card unplugged, file finished, etc.) and
# stop the thread cleanly so the UI can surface a clear message.
_READ_TIMEOUT_SECONDS = 5.0


class CaptureSource:
    """Thin wrapper over ``cv2.VideoCapture`` with a uniform open/read API.

    Kept separate from the Qt thread so it can be exercised in plain pytest
    (no Qt event loop required for the source-file regression test).
    """

    def __init__(
        self,
        device_index: int | None = None,
        source_file: Path | str | None = None,
        start_seconds: float = 0.0,
    ) -> None:
        if (device_index is None) == (source_file is None):
            raise ValueError("Pass exactly one of device_index or source_file.")
        self.device_index = device_index
        self.source_file = Path(source_file) if source_file is not None else None
        self.start_seconds = float(start_seconds) if source_file is not None else 0.0
        self._cap = None  # opened lazily so __init__ stays cheap
        self._frame_index = 0

    def open(self) -> None:
        import cv2

        if self.source_file is not None:
            target = str(self.source_file)
            if not self.source_file.is_file():
                raise FileNotFoundError(f"source file not found: {target}")
        else:
            target = self.device_index  # type: ignore[assignment]

        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open capture source: {target!r}. "
                "If this is a capture card, check Camera permission for the "
                "terminal/IDE in System Settings → Privacy → Camera."
            )
        if self.start_seconds > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, self.start_seconds * 1000.0)
            # CAP_PROP_POS_FRAMES might lag by a keyframe; refresh frame index
            # so derived ts stays aligned with the file's logical clock.
            self._frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        self._cap = cap

    def fps(self) -> float:
        import cv2

        assert self._cap is not None, "open() first"
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        # Capture cards sometimes report 0; default to 30 to avoid div-by-zero
        # downstream.  StreamingTurnExtractor only uses this for ts derivation
        # in source-file mode.
        return float(fps) if fps > 0 else 30.0

    def resolution(self) -> tuple[int, int]:
        import cv2

        assert self._cap is not None, "open() first"
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def read(self) -> tuple[int, float, np.ndarray] | None:
        """Read one frame.  Returns (frame_index, timestamp_seconds, bgr) or None on EOF/failure."""
        assert self._cap is not None, "open() first"
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            return None
        # Timestamps: source files have a meaningful CAP_PROP_POS_MSEC; live
        # devices do not, so fall back to wall-clock-since-open.  The OCR
        # pipeline only uses ts for relative window math, so monotonic-from-
        # zero is fine for both.
        import cv2

        ts_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
        if ts_ms <= 0:
            ts_ms = self._frame_index * (1000.0 / self.fps())
        self._frame_index += 1
        return (self._frame_index - 1, ts_ms / 1000.0, bgr)

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CaptureThread(QThread):
    """Reads frames from a ``CaptureSource`` and emits them via a Qt signal.

    Capture runs at the source's native rate; downstream OCR sub-samples to
    ``--ocr-fps``.  Capture-card unplug or end-of-file triggers
    ``captureFailed(reason)`` with a human-readable message.
    """

    # frameReady carries only (idx, ts) — the BGR is stored in a single-
    # element latest_frame slot under a QMutex.  Consumers call
    # ``take_latest()`` which atomically removes and returns the freshest
    # frame.  This guarantees memory stays bounded regardless of how slow
    # the OCR consumer is: when capture outpaces consumption, older frames
    # are dropped instead of accumulating in Qt's event queue.
    frameReady = pyqtSignal(int, float)
    previewFrameReady = pyqtSignal(int, float, object)
    captureStarted = pyqtSignal(str)
    captureFailed = pyqtSignal(str)

    def __init__(
        self,
        source: CaptureSource,
        emit_fps: float = 0.0,
        preview_fps: float = 0.0,
    ) -> None:
        super().__init__()
        self._source = source
        self._stop = False
        # emit_fps == 0 means "emit every frame" (legacy/debug); positive
        # values cap emission rate.  Even with the latest-frame-slot pattern
        # we keep an emit cap so we do not waste cycles signalling 60 fps
        # when OCR only consumes 2 fps.
        self._emit_period = (1.0 / emit_fps) if emit_fps > 0 else 0.0
        self._preview_period = (1.0 / preview_fps) if preview_fps > 0 else 0.0
        self._latest: tuple[int, float, np.ndarray] | None = None
        self._latest_mutex = QMutex()

    def take_latest(self) -> tuple[int, float, np.ndarray] | None:
        """Atomically pop the freshest pending frame, or None if no new frame.

        Returning None lets the consumer skip its tick when no fresh data
        has arrived since the last call — crucial when OCR briefly outpaces
        capture.
        """
        self._latest_mutex.lock()
        try:
            frame = self._latest
            self._latest = None
            return frame
        finally:
            self._latest_mutex.unlock()

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:  # noqa: D401 — Qt naming
        try:
            self._source.open()
        except Exception as exc:  # noqa: BLE001
            self.captureFailed.emit(str(exc))
            return

        w, h = self._source.resolution()
        fps = self._source.fps()
        desc = (
            f"{self._source.source_file}"
            if self._source.source_file is not None
            else f"device {self._source.device_index}"
        )
        self.captureStarted.emit(f"{desc} ({w}x{h} @ {fps:.1f}fps)")
        log.info("Capture started: %s (%dx%d @ %.1ffps)", desc, w, h, fps)

        # Source-file mode paces to the file's logical fps so the OCR worker
        # queue does not back up.  Device mode is naturally real-time bounded
        # by the capture card's frame delivery rate.
        is_file = self._source.source_file is not None
        frame_period = 1.0 / fps if (is_file and fps > 0) else 0.0
        wall_start = time.monotonic()
        first_ts: float | None = None

        last_ok = time.monotonic()
        last_emit_ts = -1.0  # sentinel — first frame always emits
        last_preview_ts = -1.0
        while not self._stop:
            frame = self._source.read()
            if frame is None:
                if time.monotonic() - last_ok > _READ_TIMEOUT_SECONDS:
                    self.captureFailed.emit(
                        "No frames for >5s — source disconnected or finished."
                    )
                    break
                # Source-file EOF returns None immediately — exit cleanly there.
                if is_file:
                    log.info("Source file exhausted at frame %d.", self._source._frame_index)
                    break
                continue
            last_ok = time.monotonic()
            idx, ts, bgr = frame
            if first_ts is None:
                first_ts = ts
            if self._emit_period <= 0 or ts >= last_emit_ts + self._emit_period:
                # Overwrite the latest-frame slot under mutex; consumers
                # call ``take_latest()`` to fetch.  Dropping the previous
                # value here is the whole point — old frames die instead of
                # piling up in Qt's event queue at 6 MB each.
                self._latest_mutex.lock()
                try:
                    self._latest = (idx, ts, bgr)
                finally:
                    self._latest_mutex.unlock()
                self.frameReady.emit(idx, ts)
                last_emit_ts = ts
            if self._preview_period > 0 and (
                last_preview_ts < 0 or ts >= last_preview_ts + self._preview_period
            ):
                self.previewFrameReady.emit(idx, ts, bgr.copy())
                last_preview_ts = ts
            if frame_period > 0:
                # Pace by ts so we stay in sync with the file's clock even if
                # individual reads are jittery.
                target_wall = wall_start + (ts - first_ts)
                slack = target_wall - time.monotonic()
                if slack > 0:
                    time.sleep(min(slack, 0.1))

        self._source.release()
        log.info("Capture thread stopped.")
