"""Real-time capture-card → OCR → PS-style overlay (macOS).

Reuses the offline pipeline (``OcrEngine``, ``frame_classifier``,
``_extract_turn_from_dense_frames``, ``_scan_prebattle_events``) so any
recall/precision improvement automatically benefits both surfaces.

Entry point: ``python -m pokemon_recorder.live`` or the
``pokemon-recorder-live`` console script (declared in pyproject.toml).
"""
