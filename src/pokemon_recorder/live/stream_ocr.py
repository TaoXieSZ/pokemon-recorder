"""Streaming wrapper around the offline turn-extraction pipeline.

Reuses every piece that already works offline:

* ``OcrEngine`` (rapidocr / coreml-rec singleton)
* ``frame_classifier.classify`` (BATTLE_TURN gate; ACTION_SELECT skips OCR)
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
import re
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from pokemon_recorder.live.hp import (
    crop_live_hp_slot,
    estimate_hp_observation_from_bar,
    parse_hp_observation,
    parse_hp_pokemon_name,
)
from pokemon_recorder.live.semantic import LiveSemanticParser
from pokemon_recorder.pipeline.frame_classifier import classify
from pokemon_recorder.pipeline.ocr import (
    OcrEngine,
    OcrToken,
    crop_turn_banner,
)
from pokemon_recorder.pipeline.turn_extractor import (
    _WINDOW_SECONDS,
    _extract_turn_from_dense_frames,
)

log = logging.getLogger(__name__)

# After this many consecutive BATTLE_RESULT frames we consider the battle
# concluded.  Three frames at 2 fps = 1.5 s, plenty for a stable result
# screen but short enough to feel responsive in the overlay.
_BATTLE_END_RUN = 3
_MIN_FORCE_FLUSH_FRAMES = 2
_MIN_FORCE_FLUSH_SECONDS = 0.75
_NOISE_TEXT_RE = re.compile(r"^[\d\s:：./\-]+$")
_CJK_TEXT_RE = re.compile(r"[\u3400-\u9fff]")
_RAW_BANNER_WIDTH_FRACTION = 0.70
_HP_SCAN_SECONDS = 1.0
_BATTLE_START_MARKERS = (
    "派出了",
    "上吧",
    "使出了",
    "开始",
    "吹起了",
    "超级进化",
    "倒下",
    "中毒",
    "畏缩",
    "命中要害",
    "效果",
    "对手的",
)
_HP_ROWS: tuple[tuple[str, str], ...] = (
    ("player1", "active"),
    ("player1", "ally"),
    ("player2", "active"),
    ("player2", "ally"),
)


class StreamingTurnExtractor(QObject):
    """Per-frame consumer that emits Turn dicts when a 2 s window completes."""

    turnReady = pyqtSignal(object)         # Turn.model_dump() dict
    rawTextReady = pyqtSignal(object)      # lightweight raw OCR transcript payload
    semanticEventReady = pyqtSignal(object)  # best-effort parsed live event payload
    hpObservationReady = pyqtSignal(object)  # visible HP/name row observation payload
    hpObservationBatchReady = pyqtSignal(object)  # per-frame HP observations for state reduction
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
        # Only frames classified BATTLE_TURN are retained; action-selection
        # and other non-turn frames advance the state machine but do not enter
        # the OCR window.
        self._dense_buffer: list[tuple[int, float, np.ndarray]] = []
        self._window_start_ts: float | None = None
        self._next_sample_ts = 0.0

        # Battle state machine
        self._battle_active = False
        self._result_run = 0
        self._turn_index = 0
        self._raw_seen: dict[str, float] = {}
        self._semantic_parser = LiveSemanticParser()
        self._next_hp_scan_ts = 0.0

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
            raw_texts: list[str] | None = None
            if not self._battle_active:
                self._raw_seen = {}
                self._semantic_parser.reset()
                raw_texts = self._read_raw_texts(ts, bgr)
                if raw_texts and not _looks_like_battle_start_text(raw_texts):
                    self.statusChanged.emit("Waiting for battle text")
                    return
                self._battle_active = True
                self._turn_index = 0
                self._window_start_ts = ts
                self._dense_buffer = []
                self._next_hp_scan_ts = ts
                self.battleStarted.emit(idx, ts)
                self.statusChanged.emit("Battle in progress")
            self._result_run = 0
            self._dense_buffer.append((idx, ts, bgr))
            self._emit_raw_text(idx, ts, bgr, texts=raw_texts)
            self._emit_hp_observations(idx, ts, bgr)
            self._maybe_flush_window(ts)
            return

        if cls == "ACTION_SELECT":
            self._result_run = 0
            if self._battle_active:
                if self._dense_buffer:
                    self._flush_window(force=True)
                self._window_start_ts = ts
                self.statusChanged.emit("Choosing action")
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
        if cls == "OTHER" and self._battle_active:
            self._emit_raw_text(idx, ts, bgr)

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
        if force and not self._has_enough_for_forced_flush(dense):
            self._reset_window()
            return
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
            if _should_emit_live_turn(payload):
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

    def _has_enough_for_forced_flush(self, dense: list[tuple[int, float, np.ndarray]]) -> bool:
        if len(dense) >= _MIN_FORCE_FLUSH_FRAMES:
            return True
        if len(dense) < 2:
            return False
        return dense[-1][1] - dense[0][1] >= _MIN_FORCE_FLUSH_SECONDS

    def _read_raw_texts(self, ts: float, bgr: np.ndarray) -> list[str]:
        crops = [
            _crop_raw_turn_banner(bgr),
            _crop_raw_battle_subtitle(bgr),
        ]
        tokens_by_crop = self._ensure_ocr().recognize_batch(
            crops,
            kinds=["turn_banner", "generic"],
        )
        return self._fresh_texts(tokens_by_crop, ts)

    def _emit_raw_text(
        self,
        idx: int,
        ts: float,
        bgr: np.ndarray,
        *,
        texts: list[str] | None = None,
    ) -> None:
        if texts is None:
            texts = self._read_raw_texts(ts, bgr)
        if texts:
            payload = {
                "frame_index": idx,
                "timestamp": ts,
                "texts": texts,
            }
            self.rawTextReady.emit(payload)
            for event in self._semantic_parser.feed(idx, ts, texts):
                self.semanticEventReady.emit(event.as_payload())

    def _emit_hp_observations(self, idx: int, ts: float, bgr: np.ndarray) -> None:
        if ts < self._next_hp_scan_ts:
            return
        self._next_hp_scan_ts = ts + _HP_SCAN_SECONDS
        crops = [crop_live_hp_slot(bgr, side, slot) for side, slot in _HP_ROWS]
        tokens_by_crop = self._ensure_ocr().recognize_batch(
            crops,
            kinds=["generic"] * len(crops),
        )
        observations: list[dict[str, Any]] = []
        for (side, slot), crop, tokens in zip(_HP_ROWS, crops, tokens_by_crop, strict=True):
            pokemon_name = parse_hp_pokemon_name(tokens)
            observation = parse_hp_observation(
                frame_index=idx,
                timestamp=ts,
                side=side,  # type: ignore[arg-type]
                slot=slot,  # type: ignore[arg-type]
                tokens=tokens,
            )
            if observation is not None and observation.pokemon is None and pokemon_name is not None:
                raw_text = [pokemon_name, *observation.raw_text]
                observation = observation.model_copy(
                    update={"pokemon": pokemon_name, "raw_text": raw_text}
                )
            if observation is None:
                observation = estimate_hp_observation_from_bar(
                    frame_index=idx,
                    timestamp=ts,
                    side=side,  # type: ignore[arg-type]
                    slot=slot,  # type: ignore[arg-type]
                    crop=crop,
                    pokemon=pokemon_name,
                )
            if observation is not None:
                observations.append(observation.as_payload())
        if observations:
            payload = {
                "frame_index": idx,
                "timestamp": ts,
                "observations": observations,
            }
            self.hpObservationBatchReady.emit(payload)
            for observation in observations:
                self.hpObservationReady.emit(observation)

    def _fresh_texts(self, token_groups: list[list[OcrToken]], ts: float) -> list[str]:
        fresh: list[str] = []
        for group in token_groups:
            for tok in group:
                text = tok.text.strip()
                if not text or tok.confidence < 0.45 or _is_noise_text(text):
                    continue
                key = " ".join(text.split())
                last_seen = self._raw_seen.get(key)
                if last_seen is not None and ts - last_seen < 5.0:
                    continue
                self._raw_seen[key] = ts
                fresh.append(text)

        # Keep memory bounded in multi-hour live sessions.
        stale = [key for key, seen_ts in self._raw_seen.items() if ts - seen_ts > 60.0]
        for key in stale:
            self._raw_seen.pop(key, None)
        return _drop_contained_fragments(fresh)


def _is_noise_text(text: str) -> bool:
    compact = text.strip()
    if not compact:
        return True
    if _NOISE_TEXT_RE.fullmatch(compact):
        return True
    if len(compact) <= 1:
        return True
    if _CJK_TEXT_RE.search(compact) is None:
        return True
    return False


def _crop_raw_turn_banner(frame: np.ndarray) -> np.ndarray:
    crop = crop_turn_banner(frame)
    w = crop.shape[1]
    if w <= 1:
        return crop
    raw_w = max(1, int(w * _RAW_BANNER_WIDTH_FRACTION))
    return crop[:, :raw_w]


def _crop_raw_battle_subtitle(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    y0 = int(h * 0.62)
    y1 = int(h * 0.86)
    x0 = int(w * 0.04)
    x1 = int(w * 0.72)
    return frame[y0:y1, x0:x1]


def _drop_contained_fragments(texts: list[str]) -> list[str]:
    result: list[str] = []
    for text in texts:
        compact = "".join(text.split())
        is_fragment = False
        for other in texts:
            if other == text:
                continue
            other_compact = "".join(other.split())
            if compact in other_compact and len(other_compact) - len(compact) >= 2:
                is_fragment = True
                break
        if not is_fragment:
            result.append(text)
    return result


def _looks_like_battle_start_text(texts: list[str]) -> bool:
    joined = "".join(texts)
    return any(marker in joined for marker in _BATTLE_START_MARKERS)


def _should_emit_live_turn(payload: dict[str, Any]) -> bool:
    """Suppress offline Turn windows that are just live OCR/HP noise."""
    if payload.get("move"):
        return True
    if payload.get("crit_flag") or payload.get("miss_flag") or payload.get("faint_event"):
        return True
    for key in ("narrative_events", "weather_events", "terrain_events", "mega_events"):
        if payload.get(key):
            return True
    return False
