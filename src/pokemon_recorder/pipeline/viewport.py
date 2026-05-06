"""Game viewport detection for Pokemon Champions Battle Recorder.

The reference video is a Bilibili livestream at 852×480 with the following
layout chrome:
  - Top header strip: ~30 px ("主包玩的游戏叫《宝可梦冠军》" + season banner)
  - Bottom footer strip: ~50 px (ad ticker + comment strip)
  - Right chat panel: ~26% of frame width (scrolling viewer comments)
  - Bottom-right face-cam overlay (contained within the chat panel area)

The game viewport is therefore approximately:
  x=0, y=30, w=int(frame_w * 0.74), h=frame_h - 30 - 50

This is a hard-coded MVP heuristic.
TODO: upgrade to edge-detection-based crop (e.g. detect the black letterbox
      boundary or the game-specific gradient) to handle other streamers/layouts.

Resolution order:
  1. ``override`` argument (explicit caller-supplied rect, clipped to frame)
  2. ``POKEMON_RECORDER_VIEWPORT`` environment variable (``"x,y,w,h"`` string)
  3. Heuristic based on Bilibili livestream layout described above
"""

from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)

_ENV_KEY = "POKEMON_RECORDER_VIEWPORT"


def _clip_viewport(
    x: int, y: int, w: int, h: int, frame_h: int, frame_w: int
) -> tuple[int, int, int, int]:
    """Clip viewport rect to frame bounds, ensuring non-zero size."""
    x = max(0, min(x, frame_w - 1))
    y = max(0, min(y, frame_h - 1))
    w = max(1, min(w, frame_w - x))
    h = max(1, min(h, frame_h - y))
    return (x, y, w, h)


def find_game_viewport(
    frame: np.ndarray,
    override: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(x, y, w, h)`` of the game viewport within *frame*.

    Resolution order: ``override`` arg → ``POKEMON_RECORDER_VIEWPORT`` env →
    Bilibili heuristic.  Result is always clipped to frame bounds.

    Parameters
    ----------
    frame:
        BGR frame array with shape ``(H, W, C)``.
    override:
        If provided, return this rect (after clipping) without checking the env.
    """
    fh, fw = frame.shape[:2]

    if override is not None:
        x, y, w, h = override
        return _clip_viewport(x, y, w, h, fh, fw)

    env_val = os.environ.get(_ENV_KEY)
    if env_val:
        try:
            parts = [int(p.strip()) for p in env_val.split(",")]
            if len(parts) == 4:
                x, y, w, h = parts
                return _clip_viewport(x, y, w, h, fh, fw)
            log.warning(
                "Ignoring malformed %s=%r — expected 'x,y,w,h'.", _ENV_KEY, env_val
            )
        except ValueError:
            log.warning(
                "Ignoring non-integer %s=%r — expected 'x,y,w,h'.", _ENV_KEY, env_val
            )

    # Bilibili livestream heuristic
    # Header ~30 px, footer ~50 px, right chat panel ~26 % of width.
    header_h = 30
    footer_h = 50
    chat_frac = 0.26
    x = 0
    y = header_h
    w = int(fw * (1.0 - chat_frac))
    h = fh - header_h - footer_h
    return _clip_viewport(x, y, w, h, fh, fw)
