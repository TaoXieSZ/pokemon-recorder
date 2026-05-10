"""Frame classifier — assigns a FrameClass label to each video frame.

Classification is performed via OpenCV template matching against anchor PNGs
stored in ``_anchors/``.  The anchors are populated by the manual Step 5.5
workflow (``python scripts/extract_anchors.py --config scripts/anchors.toml
<video>``).

When the ``_anchors/`` directory is empty (e.g., during CI or before anchor
authoring), every frame is classified as ``OTHER`` with confidence 0.0.

Color heuristics deferred — Wave 3 may add them alongside calibrated anchors.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

__all__ = ["FrameClass", "classify"]

log = logging.getLogger(__name__)

FrameClass = Literal["IDLE", "TEAM_PREVIEW", "BATTLE_TURN", "BATTLE_RESULT", "OTHER"]

_ANCHORS_PROFILE_ENV = "POKEMON_RECORDER_ANCHORS_PROFILE"
_DEFAULT_ANCHORS_DIR = Path(__file__).parent / "_anchors"


def _anchors_dir() -> Path:
    """Return the anchor-PNG directory honoring ``POKEMON_RECORDER_ANCHORS_PROFILE``.

    Default profile uses ``_anchors/``.  Setting the env var to ``livestream``
    (or any other suffix) selects ``_anchors_archive_<profile>/`` so users can
    swap between the 1920×1080 capture-card and 852×480 livestream profiles
    without overwriting active files.
    """
    profile = os.environ.get(_ANCHORS_PROFILE_ENV, "").strip()
    if not profile:
        return _DEFAULT_ANCHORS_DIR
    return Path(__file__).parent / f"_anchors_archive_{profile}"


# Back-compat alias for tests / external callers reading the constant.
_ANCHORS_DIR = _DEFAULT_ANCHORS_DIR

# Mapping from anchor label (PNG stem) to FrameClass.
_LABEL_TO_CLASS: dict[str, FrameClass] = {
    "result_win": "BATTLE_RESULT",
    "result_lose": "BATTLE_RESULT",
    "team_preview_lineup": "TEAM_PREVIEW",
    "turn_banner": "BATTLE_TURN",
    "move_panel_edge": "BATTLE_TURN",
    "hp_bar_player1": "BATTLE_TURN",
    "hp_bar_player2": "BATTLE_TURN",
}

# v0.6: lowered from 0.5 to 0.4.  Template match scores decay across a long
# livestream as UI shifts slightly (observed: 0.80 seg1 → 0.38 seg12).  At 0.5
# the classifier rejects real BATTLE_TURN frames in late segments; 0.4 recovers
# them with only a small false-positive risk.  Raise to 0.5 if non-battle UI
# elements bleed into battle segments.
_OTHER_THRESHOLD = 0.4
_CONFIDENCE_THRESHOLD = _OTHER_THRESHOLD  # alias kept for compatibility

# BATTLE_RESULT anchors (result_win/result_lose) cover large screen regions
# (banner + character + ribbon) and produce spurious 0.4-0.55 matches on many
# in-battle frames.  Require a higher floor specifically for RESULT — at the
# real end-of-battle frame the score is ~0.99, well above this threshold.
_RESULT_THRESHOLD = 0.7


@functools.lru_cache(maxsize=1)
def _load_anchors() -> dict[str, np.ndarray]:
    """Load grayscale anchor templates from ``_anchors/*.png``.

    Returns an empty dict if no anchors are present (Step 5.5 not yet run).
    The result is cached for the lifetime of the process.
    """
    anchors: dict[str, np.ndarray] = {}
    anchors_dir = _anchors_dir()
    if not anchors_dir.exists():
        return anchors
    for png in sorted(anchors_dir.glob("*.png")):
        img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            anchors[png.stem] = img
        else:
            log.warning("Failed to load anchor: %s", png)
    return anchors


def classify(frame: np.ndarray) -> tuple[FrameClass, float]:
    """Return ``(FrameClass, confidence)`` for *frame*.

    Uses template matching against loaded anchor PNGs.  Falls back to
    ``("OTHER", 0.0)`` when no anchors are present.
    """
    anchors = _load_anchors()
    if not anchors:
        return "OTHER", 0.0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    best_class: FrameClass = "OTHER"
    best_score = 0.0

    # hp_bar match without turn_banner is lower confidence
    hp_match_score = 0.0
    has_turn_banner = False

    for label, template in anchors.items():
        # Skip OCR-crop-only anchors (e.g. pokemon_name_*) that have no class
        # mapping — otherwise they default to OTHER and outscore real battle
        # anchors (the name region matches at ~0.99 throughout a battle).
        if label not in _LABEL_TO_CLASS:
            continue
        th, tw = template.shape[:2]
        fh, fw = gray.shape[:2]
        if th > fh or tw > fw:
            log.debug("Anchor %s (%dx%d) larger than frame (%dx%d); skipping", label, tw, th, fw, fh)
            continue

        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        score = float(result.max())

        mapped: FrameClass = _LABEL_TO_CLASS.get(label, "OTHER")

        if label in ("hp_bar_player1", "hp_bar_player2"):
            hp_match_score = max(hp_match_score, score * 0.8)  # lower confidence without turn_banner
        elif label == "turn_banner":
            has_turn_banner = score >= _CONFIDENCE_THRESHOLD
            if score > best_score:
                best_score = score
                best_class = mapped
        else:
            # BATTLE_RESULT anchors need a higher floor (see _RESULT_THRESHOLD).
            if mapped == "BATTLE_RESULT" and score < _RESULT_THRESHOLD:
                continue
            if score > best_score:
                best_score = score
                best_class = mapped

    # Apply hp_bar boost only if turn_banner not already dominant
    if hp_match_score > best_score and not has_turn_banner:
        best_score = hp_match_score
        best_class = "BATTLE_TURN"

    if best_score < _CONFIDENCE_THRESHOLD:
        return "OTHER", best_score

    return best_class, best_score
