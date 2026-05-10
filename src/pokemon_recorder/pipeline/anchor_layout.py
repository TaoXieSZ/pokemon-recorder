"""Loads authored anchor bboxes from scripts/anchors.toml.

Returns absolute pixel rectangles for the source video's resolution.
Replaces v0.2's viewport-fractional UI_LAYOUT placeholder coords.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

__all__ = [
    "load_anchor_bboxes",
    "get_anchor",
    "clear_cache",
]

log = logging.getLogger(__name__)

# Placeholder entry to skip — original 1080p stub in the example section.
_PLACEHOLDER_BBOX = (0, 800, 1920, 200)


def _find_project_root(start: Path) -> Path:
    """Walk up from *start* until we find a directory containing pyproject.toml."""
    current = start.resolve()
    for parent in [current, *current.parents]:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: return the start directory
    return current


_ANCHORS_PROFILE_ENV = "POKEMON_RECORDER_ANCHORS_PROFILE"


def _default_toml_path() -> Path:
    """Resolve the active ``anchors*.toml`` honoring the profile env var.

    Default → ``scripts/anchors.toml``.  ``POKEMON_RECORDER_ANCHORS_PROFILE=livestream``
    → ``scripts/anchors.livestream.toml`` (any suffix works as long as the file
    exists).  Falls back to the default toml if the profile-specific file is
    missing, so unset/typo env values do not break the loader silently.
    """
    import os

    project_root = _find_project_root(Path(__file__))
    profile = os.environ.get(_ANCHORS_PROFILE_ENV, "").strip()
    if profile:
        candidate = project_root / "scripts" / f"anchors.{profile}.toml"
        if candidate.exists():
            return candidate
        log.warning(
            "POKEMON_RECORDER_ANCHORS_PROFILE=%s but %s not found; falling back to anchors.toml",
            profile,
            candidate,
        )
    return project_root / "scripts" / "anchors.toml"


@functools.lru_cache(maxsize=1)
def load_anchor_bboxes(
    toml_path: Path | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Load anchor bboxes from *toml_path* (default: ``scripts/anchors.toml``).

    Parses all ``[[anchors]]`` entries. If a label appears multiple times,
    the **last entry wins** (re-author runs append-only).

    Skips the placeholder example entry (``bbox = [0, 800, 1920, 200]``).

    Returns ``{label: (x, y, w, h)}`` as ints.  Returns ``{}`` and logs a
    warning if the file is missing or contains no valid entries.
    """
    path = toml_path if toml_path is not None else _default_toml_path()

    if not path.exists():
        log.warning("anchors.toml not found at %s — anchor-driven crops disabled.", path)
        return {}

    try:
        import tomllib  # Python 3.11+
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            log.warning(
                "No TOML parser available (need Python 3.11+ or `pip install tomli`). "
                "Anchor-driven crops disabled."
            )
            return {}

    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except Exception as exc:
        log.warning("Failed to parse %s: %s — anchor-driven crops disabled.", path, exc)
        return {}

    entries = data.get("anchors", [])
    if not entries:
        log.warning("anchors.toml at %s contains no [[anchors]] entries.", path)
        return {}

    result: dict[str, tuple[int, int, int, int]] = {}
    for entry in entries:
        label = entry.get("label", "")
        bbox_raw = entry.get("bbox", [])
        if len(bbox_raw) != 4:
            continue
        bbox = tuple(int(v) for v in bbox_raw)
        if bbox == _PLACEHOLDER_BBOX:
            # Skip the example placeholder stub
            continue
        if label:
            result[label] = bbox  # last entry wins

    if not result:
        log.warning("anchors.toml at %s has no non-placeholder entries.", path)

    return result


def clear_cache() -> None:
    """Clear the lru_cache on load_anchor_bboxes (useful for tests).

    No-op if the function has been monkeypatched with a non-cached replacement.
    """
    fn = load_anchor_bboxes
    if hasattr(fn, "cache_clear"):
        fn.cache_clear()


def get_anchor(label: str) -> tuple[int, int, int, int] | None:
    """Return the bbox for *label*, or ``None`` if not present."""
    return load_anchor_bboxes().get(label)
