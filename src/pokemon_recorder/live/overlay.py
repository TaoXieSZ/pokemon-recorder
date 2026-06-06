"""PyQt6 floating overlay — compact Pokemon Showdown-style battle log.

Visual parity with ``server/static/replay.html``: color tokens, line patterns,
and turn-block structure mirror the classic light theme used there so both
surfaces feel like the same product.

Window behavior on macOS:

* Always-on-top (``WindowStaysOnTopHint``) so the overlay stays above the
  player feed without grabbing focus.
* Frameless (``FramelessWindowHint``) — the user drags by the title bar
  area we render ourselves.
* Tool window (``Tool``) so it does not appear in the Dock or
  Cmd-Tab carousel.
* ``WindowDoesNotAcceptFocus`` so clicking the overlay does not steal
  focus from the underlying player.
* ``WA_TranslucentBackground`` for rounded corners around the chrome.

The widget owns no OCR state; it just consumes ``turnReady`` /
``battleStarted`` / ``battleEnded`` signals from
``StreamingTurnExtractor`` and renders incrementally.
"""

from __future__ import annotations

import collections
import logging
from typing import Any

import numpy as np
from PyQt6.QtCore import QPoint, Qt, QTimer
from PyQt6.QtGui import QFont, QGuiApplication, QImage, QMouseEvent, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from pokemon_recorder.live.semantic_context import resolve_stat_change_from_snapshot

log = logging.getLogger(__name__)

# Hard cap on rendered turn blocks — older blocks above this many are
# pruned from the layout so a long-running session does not accumulate
# Qt widgets indefinitely.  Each block has ~10 child QLabels; keeping
# 50 means ~500 widgets resident, well under any memory concern.
_MAX_TURNS_VISIBLE = 50
_MAX_BATTLE_MARKERS = 10
_MAX_RECENT_HP_CHANGES = 8

# Classic Showdown-inspired tokens. Keep in sync with server/static/replay.html.
_COLORS = {
    "bg": "#f5f5f5",
    "panel": "#e8edf5",
    "log": "#ffffff",
    "border": "#c7cbd3",
    "border_strong": "#8b9bb5",
    "text": "#222222",
    "muted": "#666666",
    "accent": "#2f5f9f",
    "p1": "#225ea8",
    "p2": "#a03a3a",
    "crit": "#b00000",
    "weather": "#7b5d00",
    "mega": "#6b3f8f",
    "terrain": "#2d6b36",
    "turn_marker_bg": "#dce7f7",
    "turn_marker_fg": "#1f4f8a",
}


class _DragHandle(QFrame):
    """Top bar that lets the user drag the frameless overlay around."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._drag_start: QPoint | None = None
        self.setFixedHeight(28)
        self.setStyleSheet(
            f"background: {_COLORS['panel']};"
            f" border-bottom: 1px solid {_COLORS['border_strong']};"
            f" border-top-left-radius: 5px; border-top-right-radius: 5px;"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 3, 10, 3)
        title = QLabel("Battle Log")
        title.setStyleSheet(f"color: {_COLORS['text']}; font-weight: 600;")
        layout.addWidget(title)
        layout.addStretch(1)
        self._status = QLabel("idle")
        self._status.setStyleSheet(f"color: {_COLORS['muted']}; font-size: 10px;")
        layout.addWidget(self._status)

    def setStatus(self, text: str) -> None:  # noqa: N802 — Qt naming
        self._status.setText(text)

    def mousePressEvent(self, ev: QMouseEvent) -> None:  # noqa: N802 — Qt naming
        if ev.button() == Qt.MouseButton.LeftButton:
            self._drag_start = ev.globalPosition().toPoint() - self.window().frameGeometry().topLeft()
            ev.accept()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:  # noqa: N802 — Qt naming
        if self._drag_start is not None and ev.buttons() & Qt.MouseButton.LeftButton:
            self.window().move(ev.globalPosition().toPoint() - self._drag_start)
            ev.accept()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:  # noqa: N802 — Qt naming
        self._drag_start = None
        ev.accept()


def _line_label(text: str, color: str, *, italic: bool = False, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    style = f"color: {color}; padding: 0;"
    if italic:
        style += " font-style: italic;"
    if bold:
        style += " font-weight: 600;"
    label.setStyleSheet(style)
    return label


class _TurnBlock(QFrame):
    """One turn rendered as a stack of color-coded lines."""

    def __init__(self, payload: dict[str, Any], side_map: dict[str, str]) -> None:
        super().__init__()
        self.setStyleSheet(
            f"border-bottom: 1px solid {_COLORS['border']}; padding: 5px 0;"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 5, 0, 5)
        v.setSpacing(1)

        idx = payload.get("index", 0)
        fr = payload.get("frame_range") or [None, None]
        marker = QLabel(f"Turn {idx + 1}   <span style='color: {_COLORS['muted']}; font-size: 10px;'>frames {fr[0]}–{fr[1]}</span>")
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"background: {_COLORS['turn_marker_bg']};"
            f" color: {_COLORS['turn_marker_fg']};"
            f" border: 1px solid {_COLORS['border']};"
            f" padding: 2px 8px; border-radius: 3px; font-weight: 700;"
        )
        v.addWidget(marker)

        actor = payload.get("actor_pokemon")
        move = payload.get("move")
        target = payload.get("target_pokemon")
        damage = payload.get("damage")

        if actor or move or target or damage is not None:
            parts: list[str] = []
            if actor:
                color = _COLORS["p1"] if side_map.get(actor) == "p1" else _COLORS["p2"] if side_map.get(actor) == "p2" else _COLORS["text"]
                parts.append(f"<span style='color:{color}; font-weight:600;'>{actor}</span>")
            else:
                parts.append("?")
            parts.append("使出了")
            if move:
                parts.append(f"<span style='font-weight:600;'>{move}</span>！")
            else:
                parts.append(f"<span style='color:{_COLORS['muted']};'>(招式未识别)</span>")
            if target:
                tcolor = _COLORS["p1"] if side_map.get(target) == "p1" else _COLORS["p2"] if side_map.get(target) == "p2" else _COLORS["text"]
                parts.append(f"对 <span style='color:{tcolor}; font-weight:600;'>{target}</span>")
            if damage is not None:
                parts.append(f"<span style='color:{_COLORS['muted']}; font-style:italic;'>(造成 {damage} 伤害)</span>")
            row = QLabel(" ".join(parts))
            row.setTextFormat(Qt.TextFormat.RichText)
            row.setWordWrap(True)
            row.setStyleSheet(f"color: {_COLORS['text']};")
            v.addWidget(row)

        if payload.get("crit_flag"):
            v.addWidget(_line_label("命中要害！", _COLORS["crit"], bold=True))
        if payload.get("miss_flag"):
            v.addWidget(_line_label("招式未命中。", _COLORS["muted"], italic=True))
        if payload.get("faint_event"):
            v.addWidget(_line_label(f"{payload['faint_event']} 倒下了！", _COLORS["p2"], bold=True))
        for w in payload.get("weather_events", []) or []:
            v.addWidget(_line_label(f"Weather: {w}", _COLORS["weather"]))
        for t in payload.get("terrain_events", []) or []:
            v.addWidget(_line_label(f"Terrain: {t}", _COLORS["terrain"]))
        for m in payload.get("mega_events", []) or []:
            v.addWidget(_line_label(f"Mega: {m}", _COLORS["mega"], bold=True))
        for n in payload.get("narrative_events", []) or []:
            v.addWidget(_line_label(n, _COLORS["muted"], italic=True))


class _RawTextBlock(QFrame):
    """Raw OCR transcript lines, kept separate from structured turn parsing."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__()
        self.setStyleSheet(
            f"border-bottom: 1px solid {_COLORS['border']}; padding: 5px 0;"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 5, 0, 5)
        v.setSpacing(1)

        ts = float(payload.get("timestamp") or 0.0)
        frame_idx = payload.get("frame_index")
        marker = QLabel(
            f"OCR"
            f"   <span style='color: {_COLORS['muted']}; font-size: 10px;'>"
            f"frame {frame_idx} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"background: {_COLORS['panel']};"
            f" color: {_COLORS['accent']};"
            f" border: 1px solid {_COLORS['border']};"
            f" padding: 2px 8px; border-radius: 3px; font-weight: 700;"
        )
        v.addWidget(marker)

        for text in payload.get("texts", []) or []:
            v.addWidget(_line_label(str(text), _COLORS["text"]))


class _SemanticEventBlock(QFrame):
    """Parsed live event line derived from raw OCR."""

    def __init__(self, payload: dict[str, Any], side_map: dict[str, str]) -> None:
        super().__init__()
        self.setStyleSheet(
            f"border-bottom: 1px solid {_COLORS['border']}; padding: 5px 0;"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 5, 0, 5)
        v.setSpacing(1)

        kind = str(payload.get("kind") or "event")
        ts = float(payload.get("timestamp") or 0.0)
        marker = QLabel(
            f"Event"
            f"   <span style='color: {_COLORS['muted']}; font-size: 10px;'>"
            f"{kind} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"background: {_COLORS['turn_marker_bg']};"
            f" color: {_COLORS['turn_marker_fg']};"
            f" border: 1px solid {_COLORS['border']};"
            f" padding: 2px 8px; border-radius: 3px; font-weight: 700;"
        )
        v.addWidget(marker)

        text = _format_semantic_event(payload, side_map)
        row = QLabel(text)
        row.setTextFormat(Qt.TextFormat.RichText)
        row.setWordWrap(True)
        row.setStyleSheet(f"color: {_COLORS['text']};")
        v.addWidget(row)


class _StateSnapshotBlock(QFrame):
    """Compact observed HP and conservative KO-hint snapshot."""

    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__()
        self.setStyleSheet(
            f"border-bottom: 1px solid {_COLORS['border']}; padding: 5px 0;"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 5, 0, 5)
        v.setSpacing(1)

        marker = QLabel("HP State")
        marker.setStyleSheet(
            f"background: {_COLORS['panel']};"
            f" color: {_COLORS['accent']};"
            f" border: 1px solid {_COLORS['border']};"
            f" padding: 2px 8px; border-radius: 3px; font-weight: 700;"
        )
        v.addWidget(marker)

        slots = payload.get("slots", []) or []
        if not slots:
            v.addWidget(_line_label("HP unknown", _COLORS["muted"], italic=True))
        for slot in slots:
            v.addWidget(_line_label(_format_slot_state(slot), _COLORS["text"]))

        changes = payload.get("hp_changes", []) or []
        for change in changes:
            v.addWidget(_line_label(_format_hp_change(change), _COLORS["crit"], bold=True))

        links = payload.get("damage_links", []) or []
        if links:
            latest = links[-1]
            v.addWidget(_line_label(_format_damage_link(latest), _COLORS["crit"], bold=True))


class ReplayOverlay(QWidget):
    """PS-style log floating above the player.

    Connect signals from your ``StreamingTurnExtractor`` directly:

        overlay.connect_streamer(stream_ocr_instance)

    The overlay does not own threads — it is a passive consumer.
    """

    def __init__(
        self,
        default_size: tuple[int, int, int, int] | None = None,
        *,
        floating: bool = True,
    ) -> None:
        super().__init__()
        if floating:
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            # Click-through is implemented as "do not accept focus on click".
            # We still receive mouse events on the drag handle so positioning works.
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowTitle("Battle Log")
        self.setFont(QFont("Verdana", 12))

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._handle = _DragHandle(self)
        outer.addWidget(self._handle)

        # Side map (Pokemon name → "p1"/"p2") — populated when the offline
        # roster is available; for v0 we fill it from the first turn that
        # has both actor and target on opposing sides (heuristic) since we
        # do not get a TeamPreview signal yet from StreamingTurnExtractor.
        self._side_map: dict[str, str] = {}
        # Bounded history of rendered widgets so we can prune the oldest
        # block when the cap is exceeded — keeps Qt widget count flat in
        # multi-hour runs.
        self._turn_blocks: collections.deque[QWidget] = collections.deque(
            maxlen=_MAX_TURNS_VISIBLE
        )
        self._battle_markers: collections.deque[QWidget] = collections.deque(
            maxlen=_MAX_BATTLE_MARKERS
        )
        self._raw_blocks: collections.deque[QWidget] = collections.deque(
            maxlen=_MAX_TURNS_VISIBLE
        )
        self._raw_blocks_by_frame: dict[int, list[QWidget]] = {}
        self._raw_block_meta: dict[QWidget, tuple[float, set[str]]] = {}
        self._semantic_blocks: collections.deque[QWidget] = collections.deque(
            maxlen=_MAX_TURNS_VISIBLE
        )
        self._pending_context_events: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=10
        )
        self._state_blocks: collections.deque[QWidget] = collections.deque(maxlen=1)
        self._recent_hp_changes: collections.deque[dict[str, Any]] = collections.deque(
            maxlen=_MAX_RECENT_HP_CHANGES
        )
        self._last_semantic_payload: dict[str, Any] | None = None

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet(
            f"background: {_COLORS['bg']};"
            f" border: 1px solid {_COLORS['border_strong']};"
            f" border-bottom-left-radius: 5px;"
            f" border-bottom-right-radius: 5px;"
        )
        self._scroll.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)

        self._content = QWidget()
        self._content.setStyleSheet(f"background: {_COLORS['log']}; color: {_COLORS['text']};")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(10, 8, 10, 8)
        self._content_layout.setSpacing(0)
        self._content_layout.addStretch(1)
        self._scroll.setWidget(self._content)

        outer.addWidget(self._scroll, 1)

        if floating:
            self._apply_position(default_size)
        elif default_size is not None:
            _x, _y, w, h = default_size
            self.resize(w, h)

    # ---- public API used by app.py -------------------------------------------------

    def connect_streamer(self, streamer) -> None:
        streamer.turnReady.connect(self._on_turn)
        if hasattr(streamer, "rawTextReady"):
            streamer.rawTextReady.connect(self._on_raw_text)
        if hasattr(streamer, "semanticEventReady"):
            streamer.semanticEventReady.connect(self._on_semantic_event)
        streamer.battleStarted.connect(self._on_battle_started)
        streamer.battleEnded.connect(self._on_battle_ended)
        streamer.statusChanged.connect(self._handle.setStatus)

    # ---- slots ---------------------------------------------------------------------

    def _on_turn(self, payload: dict[str, Any]) -> None:
        # Lazy side map — first time we see a Pokemon as actor it gets p1 by
        # convention, and the corresponding target on the opposite side.  This
        # is a v0 heuristic; v1 will use the offline roster API.
        actor = payload.get("actor_pokemon")
        target = payload.get("target_pokemon")
        if actor and actor not in self._side_map:
            self._side_map[actor] = "p1" if not self._side_map else self._side_map.get(actor, "p1")
        if target and target not in self._side_map and actor:
            self._side_map[target] = "p2" if self._side_map.get(actor) == "p1" else "p1"

        block = _TurnBlock(payload, self._side_map)
        # Insert before the trailing stretch so blocks stack from top.
        self._content_layout.insertWidget(self._content_layout.count() - 1, block)
        self._track_widget(self._turn_blocks, block)
        self._scroll_to_bottom()

    def _on_raw_text(self, payload: dict[str, Any]) -> None:
        payload = _filtered_raw_payload(payload)
        if payload is None:
            return
        block = _RawTextBlock(payload)
        self._content_layout.insertWidget(self._content_layout.count() - 1, block)
        self._track_widget(self._raw_blocks, block)
        self._raw_block_meta[block] = (
            float(payload.get("timestamp") or 0.0),
            set(payload.get("texts", []) or []),
        )
        frame_key = self._frame_key(payload.get("frame_index"))
        if frame_key is not None:
            self._raw_blocks_by_frame.setdefault(frame_key, []).append(block)
            self._prune_raw_frame_index()
        self._scroll_to_bottom()

    def _on_semantic_event(self, payload: dict[str, Any]) -> None:
        if _is_duplicate_damage_payload(payload, self._last_semantic_payload):
            return
        self._drop_raw_blocks_for_event(payload)
        if _needs_context_resolution(payload):
            self._pending_context_events.append(dict(payload))
            return
        self._render_semantic_event(payload)

    def _render_semantic_event(self, payload: dict[str, Any]) -> None:
        actor = payload.get("actor")
        target = payload.get("target")
        if actor and actor not in self._side_map:
            self._side_map[actor] = "p1" if not self._side_map else self._side_map.get(actor, "p1")
        if target and target not in self._side_map and actor:
            self._side_map[target] = "p2" if self._side_map.get(actor) == "p1" else "p1"
        block = _SemanticEventBlock(payload, self._side_map)
        self._content_layout.insertWidget(self._content_layout.count() - 1, block)
        self._track_widget(self._semantic_blocks, block)
        self._last_semantic_payload = payload
        self._scroll_to_bottom()

    def on_state_snapshot(self, payload: dict[str, Any]) -> None:
        self._flush_context_events(payload)
        for change in payload.get("hp_changes", []) or []:
            self._recent_hp_changes.append(dict(change))
        display_payload = {**payload, "hp_changes": list(self._recent_hp_changes)}
        block = _StateSnapshotBlock(display_payload)
        while self._state_blocks:
            widget = self._state_blocks.popleft()
            self._content_layout.removeWidget(widget)
            widget.deleteLater()
        self._content_layout.insertWidget(self._content_layout.count() - 1, block)
        self._track_widget(self._state_blocks, block)
        self._scroll_to_bottom()

    def _on_battle_started(self, frame_idx: int, ts: float) -> None:
        self.clear_battle_log()
        marker = QLabel(
            f"<b>Battle started</b>"
            f"<span style='color:{_COLORS['muted']}; font-size:10px;'>"
            f" frame {frame_idx} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"color: {_COLORS['accent']}; padding: 5px 0;"
        )
        self._content_layout.insertWidget(self._content_layout.count() - 1, marker)
        self._track_widget(self._battle_markers, marker)
        self._scroll_to_bottom()

    def _on_battle_ended(self, frame_idx: int, ts: float) -> None:
        marker = QLabel(
            f"<b>Battle ended</b>"
            f"<span style='color:{_COLORS['muted']}; font-size:10px;'>"
            f" frame {frame_idx} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"color: {_COLORS['p1']}; padding: 5px 0;"
        )
        self._content_layout.insertWidget(self._content_layout.count() - 1, marker)
        self._track_widget(self._battle_markers, marker)
        self._scroll_to_bottom()

    # ---- helpers -------------------------------------------------------------------

    def clear_battle_log(self) -> None:
        for history in (
            self._turn_blocks,
            self._raw_blocks,
            self._semantic_blocks,
            self._state_blocks,
            self._battle_markers,
        ):
            while history:
                widget = history.popleft()
                self._content_layout.removeWidget(widget)
                widget.deleteLater()
        self._raw_blocks_by_frame.clear()
        self._raw_block_meta.clear()
        self._pending_context_events.clear()
        self._recent_hp_changes.clear()
        self._last_semantic_payload = None
        self._side_map = {}

    def _track_widget(self, history: collections.deque[QWidget], widget: QWidget) -> None:
        """Append *widget* and prune the oldest if the deque overflows.

        ``deque(maxlen=N).append`` silently drops the oldest, so we evict
        BEFORE appending and then call ``deleteLater`` on the evicted
        widget — that removes it from the parent layout and schedules Qt
        cleanup.  Without this the widgets would leak until the overlay
        closes.
        """
        if history.maxlen is not None and len(history) >= history.maxlen:
            evicted = history[0]
            self._content_layout.removeWidget(evicted)
            evicted.deleteLater()
        history.append(widget)

    def _drop_raw_blocks_for_event(self, payload: dict[str, Any]) -> None:
        self._drop_raw_blocks_for_frame(payload.get("frame_index"))
        raw_texts = {str(text).strip() for text in payload.get("raw_text", []) or [] if str(text).strip()}
        if not raw_texts:
            return
        event_ts = float(payload.get("timestamp") or 0.0)
        for widget, (raw_ts, texts) in list(self._raw_block_meta.items()):
            if abs(event_ts - raw_ts) <= 4.0 and texts & raw_texts:
                self._remove_raw_widget(widget)
        self._prune_raw_frame_index()

    def _drop_raw_blocks_for_frame(self, frame_idx: Any) -> None:
        frame_key = self._frame_key(frame_idx)
        if frame_key is None:
            return
        for widget in self._raw_blocks_by_frame.pop(frame_key, []):
            self._remove_raw_widget(widget)
        self._prune_raw_frame_index()

    def _remove_raw_widget(self, widget: QWidget) -> None:
        self._raw_block_meta.pop(widget, None)
        try:
            self._raw_blocks.remove(widget)
        except ValueError:
            pass
        self._content_layout.removeWidget(widget)
        widget.deleteLater()

    def _prune_raw_frame_index(self) -> None:
        live_raw_blocks = set(self._raw_blocks)
        for widget in list(self._raw_block_meta):
            if widget not in live_raw_blocks:
                del self._raw_block_meta[widget]
        for frame_key, widgets in list(self._raw_blocks_by_frame.items()):
            kept = [widget for widget in widgets if widget in live_raw_blocks]
            if kept:
                self._raw_blocks_by_frame[frame_key] = kept
            else:
                del self._raw_blocks_by_frame[frame_key]

    def _flush_context_events(self, snapshot: dict[str, Any]) -> None:
        if not self._pending_context_events:
            return
        pending = list(self._pending_context_events)
        self._pending_context_events.clear()
        for payload in pending:
            resolved = resolve_stat_change_from_snapshot(payload, snapshot)
            if resolved is not None:
                self._render_semantic_event(resolved)
            else:
                self._pending_context_events.append(payload)

    @staticmethod
    def _frame_key(frame_idx: Any) -> int | None:
        try:
            return int(frame_idx)
        except (TypeError, ValueError):
            return None

    def _scroll_to_bottom(self) -> None:
        def _apply() -> None:
            try:
                bar = self._scroll.verticalScrollBar()
                bar.setValue(bar.maximum())
            except RuntimeError:
                return

        _apply()
        for delay_ms in (0, 16, 50, 120):
            QTimer.singleShot(delay_ms, _apply)

    def _on_scroll_range_changed(self, _minimum: int, maximum: int) -> None:
        try:
            self._scroll.verticalScrollBar().setValue(maximum)
        except RuntimeError:
            return

    def _apply_position(self, override: tuple[int, int, int, int] | None) -> None:
        if override is not None:
            x, y, w, h = override
            self.setGeometry(x, y, w, h)
            return
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(360, 640)
            return
        geom = screen.availableGeometry()
        w, h = 360, 640
        margin = 16
        self.setGeometry(geom.right() - w - margin, geom.top() + margin, w, h)


class CapturePreviewWindow(QWidget):
    """One-window capture preview with the battle log docked beside it."""

    def __init__(self, default_size: tuple[int, int, int, int] | None = None) -> None:
        super().__init__()
        self.setWindowTitle("Pokemon Recorder Live")
        self.setFont(QFont("Verdana", 12))
        self._last_pixmap: QPixmap | None = None

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        self._video = QLabel("Waiting for capture...")
        self._video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video.setMinimumSize(640, 360)
        self._video.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._video.setStyleSheet(
            "background: #111111;"
            " color: #d8d8d8;"
            " border: 1px solid #8b9bb5;"
            " font-size: 13px;"
        )
        root.addWidget(self._video, 1)

        self.log = ReplayOverlay(default_size=(0, 0, 360, 640), floating=False)
        self.log.setMinimumWidth(320)
        self.log.setMaximumWidth(420)
        root.addWidget(self.log, 0)

        self.setStyleSheet("background: #f5f5f5; color: #222222;")
        self._apply_position(default_size)

    def connect_streamer(self, streamer) -> None:
        self.log.connect_streamer(streamer)

    def on_state_snapshot(self, payload: dict[str, Any]) -> None:
        self.log.on_state_snapshot(payload)

    def update_preview_frame(self, _idx: int, _ts: float, bgr: np.ndarray) -> None:
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            return
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w, channels = rgb.shape
        image = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(image)
        self._paint_scaled_frame()

    def resizeEvent(self, event) -> None:  # noqa: N802 — Qt naming
        super().resizeEvent(event)
        self._paint_scaled_frame()

    def _paint_scaled_frame(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self._video.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video.setPixmap(scaled)

    def _apply_position(self, override: tuple[int, int, int, int] | None) -> None:
        if override is not None:
            x, y, w, h = override
            self.setGeometry(x, y, w, h)
            return
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1280, 720)
            return
        geom = screen.availableGeometry()
        w = min(1280, max(960, geom.width() - 96))
        h = min(720, max(540, geom.height() - 96))
        self.setGeometry(
            geom.left() + (geom.width() - w) // 2,
            geom.top() + (geom.height() - h) // 2,
            w,
            h,
        )


def _format_semantic_event(payload: dict[str, Any], side_map: dict[str, str]) -> str:
    actor = payload.get("actor")
    nickname = payload.get("nickname")
    move = payload.get("move")
    target = payload.get("target")
    damage = payload.get("damage")
    effect = payload.get("effect")
    uncertain = bool(payload.get("uncertain"))

    parts: list[str] = []
    if actor:
        color = _COLORS["p1"] if side_map.get(actor) == "p1" else _COLORS["p2"] if side_map.get(actor) == "p2" else _COLORS["text"]
        parts.append(f"<span style='color:{color}; font-weight:600;'>{actor}</span>")
    elif nickname:
        parts.append(f"<span style='font-weight:600;'>{nickname}?</span>")
    if move:
        parts.append("使出了")
        parts.append(f"<span style='font-weight:600;'>{move}</span>！")
    if target:
        tcolor = _COLORS["p1"] if side_map.get(target) == "p1" else _COLORS["p2"] if side_map.get(target) == "p2" else _COLORS["text"]
        parts.append(f"对 <span style='color:{tcolor}; font-weight:600;'>{target}</span>")
    if damage is not None:
        parts.append(f"<span style='color:{_COLORS['crit']}; font-weight:600;'>(造成 {damage} 伤害)</span>")
    if effect:
        parts.append(f"<span style='color:{_COLORS['muted']};'>{effect}</span>")
    if not parts:
        raw = " / ".join(str(text) for text in payload.get("raw_text", []) or [])
        parts.append(raw or str(payload.get("kind") or "event"))
    if uncertain:
        parts.append(f"<span style='color:{_COLORS['muted']}; font-style:italic;'>(不确定)</span>")
    return " ".join(parts)


def _format_slot_state(slot: dict[str, Any]) -> str:
    name = _display_name(slot)
    hp = "HP unknown"
    current_hp = slot.get("current_hp")
    max_hp = slot.get("max_hp")
    percent = slot.get("percent")
    if current_hp is not None and max_hp is not None:
        hp = f"{current_hp}/{max_hp}"
    elif percent is not None:
        hp = f"{percent}%"
    return f"{name} {hp}"


def _format_hp_change(change: dict[str, Any]) -> str:
    name = _display_name(change)
    delta = int(change.get("delta") or 0)
    sign = "+" if delta > 0 else ""
    if change.get("mode") == "exact":
        current = change.get("current_hp")
        previous = change.get("previous_current_hp")
        suffix = f" ({previous}->{current})" if previous is not None and current is not None else ""
        return f"{name}: HP {sign}{delta}{suffix}"
    percent = change.get("percent")
    previous_percent = change.get("previous_percent")
    suffix = (
        f" ({previous_percent}%->{percent}%)"
        if previous_percent is not None and percent is not None
        else ""
    )
    return f"{name}: HP {sign}{delta}%{suffix}"


def _display_name(payload: dict[str, Any]) -> str:
    if payload.get("pokemon"):
        return str(payload["pokemon"])
    if payload.get("nickname"):
        return f"{payload['nickname']}?"
    return f"{payload.get('side')}/{payload.get('slot')}"


def _format_damage_link(link: dict[str, Any]) -> str:
    target = link.get("target_name") or "target unknown"
    status = link.get("status") or "unresolved"
    damage = link.get("damage")
    hint = link.get("ko_hint") or "unknown"
    if status == "resolved":
        return f"{target}: last hit {damage} | {hint}"
    if status == "ambiguous":
        return f"last hit {damage}: ambiguous target"
    return f"last hit {damage}: target unknown"


def _filtered_raw_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    texts = [str(text).strip() for text in payload.get("texts", []) or [] if str(text).strip()]
    visible_texts = [text for text in texts if not _looks_like_partial_stat_noise(text)]
    if not visible_texts:
        return None
    return {**payload, "texts": visible_texts}


def _looks_like_partial_stat_noise(text: str) -> bool:
    compact = text.strip(" !！。.,，")
    return (
        len(compact) <= 8
        and ("高了" in compact or "低了" in compact)
        and ("提高" not in compact and "降低" not in compact)
        and any(token in compact for token in ("攻", "防", "速度", "命中", "闪避"))
    )


def _needs_context_resolution(payload: dict[str, Any]) -> bool:
    effect = str(payload.get("effect") or "")
    return (
        payload.get("kind") == "stat_change"
        and bool(payload.get("uncertain"))
        and not payload.get("actor")
        and ("提高" in effect or "降低" in effect)
        and any(str(text).strip().startswith("对手的") for text in payload.get("raw_text", []) or [])
    )


def _is_duplicate_damage_payload(
    payload: dict[str, Any],
    previous: dict[str, Any] | None,
) -> bool:
    if previous is None or payload.get("kind") != "damage":
        return False
    return (
        previous.get("actor") == payload.get("actor")
        and previous.get("move") == payload.get("move")
        and previous.get("target") == payload.get("target")
        and previous.get("damage") == payload.get("damage")
        and abs(float(payload.get("timestamp") or 0.0) - float(previous.get("timestamp") or 0.0))
        <= 1.0
    )
