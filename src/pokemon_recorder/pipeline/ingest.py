"""Video ingest — sub-sampled frame streaming and dense-window seek.

Primary decoder: PyAV (``import av``).
Fallback decoder: OpenCV ``cv2.VideoCapture``.

Both APIs yield ``(frame_index, timestamp_seconds, bgr_ndarray)`` tuples.
``frame_index`` is the zero-based index in the source stream, not the
emit-counter.  Sub-sampling is time-based so VFR sources are handled
correctly.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import numpy as np

from pokemon_recorder.domain.models import VideoSource

__all__ = ["iter_frames", "iter_window", "probe"]

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


def probe(path: Path | str) -> VideoSource:
    """Return a :class:`VideoSource` populated from *path* metadata."""
    resolved = Path(path).resolve()
    try:
        import av  # type: ignore

        with av.open(str(resolved)) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate or stream.base_rate or 25)
            w = stream.width
            h = stream.height
            dur = float(container.duration or 0) / av.time_base if container.duration else 0.0
    except Exception:
        import cv2

        cap = cv2.VideoCapture(str(resolved))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        dur = total / fps if fps else 0.0
        cap.release()

    return VideoSource(
        path=str(resolved),
        fps=fps,
        resolution=(w, h),
        duration_seconds=dur,
        downloaded_from=None,
    )


# ---------------------------------------------------------------------------
# PyAV helpers
# ---------------------------------------------------------------------------


def _iter_frames_av(
    path: Path, target_fps: float
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Inner loop using PyAV."""
    import av  # type: ignore

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.skip_frame = "NONREF"  # speed hint

        time_base = float(stream.time_base)
        avg_rate = float(stream.average_rate or stream.base_rate or 25)
        total_frames = stream.frames or 0
        total_dur = float(container.duration or 0) / av.time_base if container.duration else 0.0

        sanity_cap = int(total_dur * target_fps) + 5 if total_dur > 0 else int(total_frames + 5)
        interval = 1.0 / target_fps

        last_emitted_ts = -interval
        decode_counter = -1
        emitted = 0

        for packet in container.demux(stream):
            for frame in packet.decode():
                decode_counter += 1
                pts = frame.pts
                if pts is None:
                    pts = int(decode_counter * (1.0 / avg_rate) / time_base)
                ts = float(pts) * time_base

                if ts < last_emitted_ts + interval:
                    continue

                bgr = frame.to_ndarray(format="bgr24")
                last_emitted_ts = ts
                emitted += 1
                # Absolute source-stream frame index, derived from timestamp.
                # decode_counter is a decoder-state counter (skip_frame="NONREF"
                # discards B frames so it doesn't match true frame numbers);
                # ts * src_fps is the only stable absolute index across both
                # backends and across iter_frames vs iter_window.
                yield int(round(ts * avg_rate)), ts, bgr

                if emitted >= sanity_cap:
                    return


def _iter_window_av(
    path: Path, start_ts: float, end_ts: float, target_fps: float | None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Inner loop using PyAV for a dense window."""
    import av  # type: ignore

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        src_fps = float(stream.average_rate) if stream.average_rate else 30.0

        seek_ts = int(start_ts / av.time_base)
        container.seek(seek_ts, any_frame=False, backward=True)

        interval = 1.0 / target_fps if target_fps is not None else 0.0
        last_emitted_ts = start_ts - interval - 1.0

        for packet in container.demux(stream):
            for frame in packet.decode():
                pts = frame.pts
                if pts is None:
                    continue
                ts = float(pts) * time_base

                if ts > end_ts + 0.001:
                    return

                if ts < start_ts - 0.001:
                    continue

                if target_fps is not None and ts < last_emitted_ts + interval:
                    continue

                bgr = frame.to_ndarray(format="bgr24")
                last_emitted_ts = ts
                # Absolute source-stream frame index, derived from timestamp.
                # Matches the cv2 backend and the module-level contract.
                frame_index = int(round(ts * src_fps))
                yield frame_index, ts, bgr


# ---------------------------------------------------------------------------
# OpenCV fallbacks
# ---------------------------------------------------------------------------


def _iter_frames_cv2(
    path: Path, target_fps: float
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Inner loop using OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_dur = total / src_fps if src_fps else 0.0
    sanity_cap = int(total_dur * target_fps) + 5 if total_dur > 0 else int(total + 5)

    interval = 1.0 / target_fps
    last_emitted_ts = -interval
    frame_index = -1
    emitted = 0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frame_index += 1
            ts = frame_index / src_fps

            if ts < last_emitted_ts + interval:
                continue

            last_emitted_ts = ts
            emitted += 1
            yield frame_index, ts, bgr

            if emitted >= sanity_cap:
                break
    finally:
        cap.release()


def _iter_window_cv2(
    path: Path, start_ts: float, end_ts: float, target_fps: float | None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Inner loop using OpenCV for a dense window."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_MSEC, start_ts * 1000)

    interval = 1.0 / target_fps if target_fps is not None else 0.0
    last_emitted_ts = start_ts - interval - 1.0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            ts = pos_ms / 1000.0

            if ts > end_ts + 0.001:
                break

            if target_fps is not None and ts < last_emitted_ts + interval:
                continue

            last_emitted_ts = ts
            # frame_index approximated from position
            frame_index = int(ts * src_fps)
            yield frame_index, ts, bgr
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Public APIs
# ---------------------------------------------------------------------------


def iter_frames(
    path: Path | str, target_fps: float = 4.0
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield sub-sampled frames from *path* at approximately *target_fps*.

    Yields ``(frame_index, timestamp_seconds, bgr_ndarray)``.

    ``frame_index`` is the zero-based source-stream index of the underlying
    frame (not the emit counter).  Sub-sampling is time-based, so the function
    handles VFR sources correctly.

    PyAV is used as the primary decoder; OpenCV is the fallback.
    """
    resolved = Path(path).resolve()
    try:
        import av  # noqa: F401 — probe for availability

        yield from _iter_frames_av(resolved, target_fps)
    except Exception as exc:
        log.warning("PyAV failed (%s), falling back to cv2: %s", type(exc).__name__, exc)
        yield from _iter_frames_cv2(resolved, target_fps)


def iter_window(
    path: Path | str,
    start_ts: float,
    end_ts: float,
    target_fps: float | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield frames from *path* in the half-open window ``[start_ts, end_ts]``.

    Used for high-fps overlay recovery (B4 — sub-250 ms crit/miss overlays).
    If *target_fps* is ``None``, every frame in the window is yielded.
    Otherwise, sub-sampling is applied as in :func:`iter_frames`.

    PyAV is used as the primary decoder; OpenCV is the fallback.
    """
    resolved = Path(path).resolve()
    try:
        import av  # noqa: F401

        yield from _iter_window_av(resolved, start_ts, end_ts, target_fps)
    except Exception as exc:
        log.warning("PyAV failed (%s), falling back to cv2: %s", type(exc).__name__, exc)
        yield from _iter_window_cv2(resolved, start_ts, end_ts, target_fps)
