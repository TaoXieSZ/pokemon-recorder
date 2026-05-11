"""PyQt6 floating overlay — PS-style scrolling battle log.

Visual parity with ``server/static/replay.html``: the color tokens, line
patterns, and turn-block structure mirror the dark theme used there so
both surfaces feel like the same product.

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

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QFont, QGuiApplication, QMouseEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

log = logging.getLogger(__name__)

# Hard cap on rendered turn blocks — older blocks above this many are
# pruned from the layout so a long-running session does not accumulate
# Qt widgets indefinitely.  Each block has ~10 child QLabels; keeping
# 50 means ~500 widgets resident, well under any memory concern.
_MAX_TURNS_VISIBLE = 50
_MAX_BATTLE_MARKERS = 10

# Color tokens lifted from server/static/replay.html (dark theme).  Keep
# in sync if either surface changes.
_COLORS = {
    "bg": "#0e1116",
    "panel": "#161b22",
    "border": "#21262d",
    "border_strong": "#30363d",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#58a6ff",
    "p1": "#79c0ff",
    "p2": "#ff7b72",
    "crit": "#f85149",
    "weather": "#d29922",
    "mega": "#d2a8ff",
    "terrain": "#56d364",
    "turn_marker_bg": "#1f6feb33",
    "turn_marker_fg": "#79c0ff",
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
            f" border-top-left-radius: 8px; border-top-right-radius: 8px;"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 4, 12, 4)
        title = QLabel("Battle Replay")
        title.setStyleSheet(f"color: {_COLORS['text']}; font-weight: 600;")
        layout.addWidget(title)
        layout.addStretch(1)
        self._status = QLabel("idle")
        self._status.setStyleSheet(f"color: {_COLORS['muted']}; font-size: 11px;")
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
    style = f"color: {color}; padding: 1px 0;"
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
            f"border-bottom: 1px dashed {_COLORS['border']}; padding: 8px 0;"
        )
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 6, 0, 6)
        v.setSpacing(2)

        idx = payload.get("index", 0)
        fr = payload.get("frame_range") or [None, None]
        marker = QLabel(f"Turn {idx + 1}   <span style='color: {_COLORS['muted']}; font-size: 10px;'>frames {fr[0]}–{fr[1]}</span>")
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"background: {_COLORS['turn_marker_bg']};"
            f" color: {_COLORS['turn_marker_fg']};"
            f" padding: 3px 10px; border-radius: 4px; font-weight: 700;"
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
            v.addWidget(_line_label(f"☁ {w}", _COLORS["weather"]))
        for t in payload.get("terrain_events", []) or []:
            v.addWidget(_line_label(f"▓ {t}", _COLORS["terrain"]))
        for m in payload.get("mega_events", []) or []:
            v.addWidget(_line_label(f"✦ {m}", _COLORS["mega"], bold=True))
        for n in payload.get("narrative_events", []) or []:
            v.addWidget(_line_label(n, _COLORS["muted"], italic=True))


class ReplayOverlay(QWidget):
    """PS-style log floating above the player.

    Connect signals from your ``StreamingTurnExtractor`` directly:

        overlay.connect_streamer(stream_ocr_instance)

    The overlay does not own threads — it is a passive consumer.
    """

    def __init__(self, default_size: tuple[int, int, int, int] | None = None) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        # Click-through is implemented as "do not accept focus on click".
        # We still receive mouse events on the drag handle so positioning works.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setWindowTitle("Battle Replay")
        self.setFont(QFont("Helvetica Neue", 13))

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

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet(
            f"background: {_COLORS['bg']};"
            f" border: 1px solid {_COLORS['border_strong']};"
            f" border-bottom-left-radius: 8px;"
            f" border-bottom-right-radius: 8px;"
        )

        self._content = QWidget()
        self._content.setStyleSheet(f"background: {_COLORS['bg']}; color: {_COLORS['text']};")
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(16, 12, 16, 12)
        self._content_layout.setSpacing(0)
        self._content_layout.addStretch(1)
        self._scroll.setWidget(self._content)

        outer.addWidget(self._scroll, 1)

        self._apply_position(default_size)

    # ---- public API used by app.py -------------------------------------------------

    def connect_streamer(self, streamer) -> None:
        streamer.turnReady.connect(self._on_turn)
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
        # Auto-scroll to bottom on each new turn.
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_battle_started(self, frame_idx: int, ts: float) -> None:
        marker = QLabel(
            f"<b>== BATTLE START ==</b>"
            f"<span style='color:{_COLORS['muted']}; font-size:10px;'>"
            f" frame {frame_idx} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"color: {_COLORS['accent']}; padding: 6px 0;"
        )
        self._content_layout.insertWidget(self._content_layout.count() - 1, marker)
        self._track_widget(self._battle_markers, marker)

    def _on_battle_ended(self, frame_idx: int, ts: float) -> None:
        marker = QLabel(
            f"<b>== BATTLE END ==</b>"
            f"<span style='color:{_COLORS['muted']}; font-size:10px;'>"
            f" frame {frame_idx} · {ts:.1f}s"
            f"</span>"
        )
        marker.setTextFormat(Qt.TextFormat.RichText)
        marker.setStyleSheet(
            f"color: {_COLORS['p1']}; padding: 6px 0;"
        )
        self._content_layout.insertWidget(self._content_layout.count() - 1, marker)
        self._track_widget(self._battle_markers, marker)

    # ---- helpers -------------------------------------------------------------------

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
