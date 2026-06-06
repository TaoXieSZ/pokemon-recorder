"""OCR layer — RapidOCR singleton wrapper and crop helpers.

Single-threaded MVP: ``OcrEngine`` is NOT thread-safe. The pipeline (Step 11)
processes segments sequentially and never accesses the singleton concurrently.

Explicitly forbidden imports — this module must NEVER import:
  - pytesseract
  - paddleocr

UI_LAYOUT uses **viewport-relative** fractional coordinates (x, y, w, h) in
[0.0, 1.0] measured against the game viewport rect returned by
``find_game_viewport``.  Use ``_to_pixels`` to convert to absolute frame
pixel coordinates.

v0.3: Anchor-driven crop helpers consult ``anchor_layout.get_anchor(label)``
first; fall back to viewport-fractional UI_LAYOUT when anchor is absent.
"""

from __future__ import annotations

import logging
import os
import sys as _sys
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

# Safeguard: ensure forbidden OCR engines are never imported here.
assert "pytesseract" not in _sys.modules, "pytesseract must not be imported in ocr.py"
assert "paddleocr" not in _sys.modules, "paddleocr must not be imported in ocr.py"

__all__ = [
    "OcrToken",
    "OcrCropKind",
    "OcrBackendUnavailable",
    "CoreMlRecBackend",
    "OcrEngine",
    "UI_LAYOUT",
    "crop_hp_bar",
    "crop_move_box",
    "crop_damage_overlay",
    "crop_pokemon_nameplate",
    "crop_result_banner",
    "crop_turn_banner",
    "crop_move_panel",
    "crop_weather_hud",
    "crop_combined_hp",
    "crop_hp_row",
    "crop_pokemon_name",
]

log = logging.getLogger(__name__)

OcrCropKind = Literal[
    "generic",
    "pokemon_name",
    "turn_banner",
    "move_panel",
    "result_banner",
    "weather_hud",
]

_COREML_BACKEND_ENV = "POKEMON_RECORDER_OCR_BACKEND"
_COREML_BACKEND_VALUE = "coreml-rec"
_COREML_KINDS_ENV = "POKEMON_RECORDER_OCR_COREML_KINDS"
_COREML_STRICT_ENV = "POKEMON_RECORDER_OCR_COREML_STRICT"
_COREML_ELIGIBLE_KINDS: set[OcrCropKind] = {
    "pokemon_name",
    "turn_banner",
    "move_panel",
}
_COREML_DEFAULT_KINDS: set[OcrCropKind] = {"pokemon_name"}
_COREML_INPUT_SHAPE = (1, 3, 48, 320)
_COREML_CACHE_DIR = Path(".omc/coreml-cache")

# ---------------------------------------------------------------------------
# Token type
# ---------------------------------------------------------------------------

OcrToken = NamedTuple(
    "OcrToken",
    [
        ("text", str),
        ("confidence", float),
        ("bbox", tuple[int, int, int, int]),  # x, y, w, h
    ],
)


class OcrBackendUnavailable(RuntimeError):
    """Raised when an optional OCR backend cannot produce trustworthy output."""


class CoreMlRecBackend:
    """Recognition-only ONNX Runtime/CoreML backend for pre-cropped text regions.

    This backend intentionally does not run OCR detection or classification. It
    accepts one already-isolated crop and returns one token whose bbox is the
    whole crop. It is opt-in and used only for eligible anchor-crop kinds.
    """

    provider_options = {
        "ModelFormat": "MLProgram",
        "MLComputeUnits": "ALL",
        "RequireStaticInputShapes": "1",
        "ModelCacheDirectory": str(_COREML_CACHE_DIR),
    }

    def __init__(
        self,
        model_path: str | Path | None = None,
        keys_path: str | Path | None = None,
        *,
        session=None,
        input_name: str | None = None,
        characters: list[str] | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else _find_coreml_rec_model()
        self.keys_path = Path(keys_path) if keys_path is not None else _find_coreml_rec_keys()
        self.session = session
        self.input_name = input_name
        self.characters = characters

        if self.session is None:
            if self.model_path is None:
                raise OcrBackendUnavailable("CoreML rec model path is unavailable")
            if not self.model_path.exists():
                raise OcrBackendUnavailable(f"CoreML rec model not found: {self.model_path}")
            if self.keys_path is None:
                raise OcrBackendUnavailable("CoreML rec character dictionary is unavailable")
            if not self.keys_path.exists():
                raise OcrBackendUnavailable(f"CoreML rec keys not found: {self.keys_path}")
            self.characters = _load_ctc_characters(self.keys_path)
            self.session = self._create_session(self.model_path)
            self._validate_session_shape()
            self.input_name = self.session.get_inputs()[0].name
        else:
            if self.characters is None:
                if self.keys_path is None:
                    raise OcrBackendUnavailable("CoreML rec characters are unavailable")
                self.characters = _load_ctc_characters(self.keys_path)
            if self.input_name is None:
                inputs = self.session.get_inputs()
                if not inputs:
                    raise OcrBackendUnavailable("CoreML rec session has no inputs")
                self.input_name = inputs[0].name
            self._validate_session_shape()

    @classmethod
    def artifact_paths(cls) -> dict[str, str | None]:
        model = _find_coreml_rec_model()
        keys = _find_coreml_rec_keys()
        return {
            "model": str(model) if model is not None else None,
            "keys": str(keys) if keys is not None else None,
        }

    @classmethod
    def provider_config(cls) -> dict[str, object]:
        providers: list[object] = [("CoreMLExecutionProvider", dict(cls.provider_options))]
        strict = _coreml_strict_enabled()
        if not strict:
            providers.append("CPUExecutionProvider")
        return {
            "providers": providers,
            "input_shape": list(_COREML_INPUT_SHAPE),
            "strict": strict,
            "disable_cpu_ep_fallback": strict,
        }

    def _create_session(self, model_path: Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise OcrBackendUnavailable("onnxruntime is not installed") from exc

        available = set(ort.get_available_providers())
        if "CoreMLExecutionProvider" not in available:
            raise OcrBackendUnavailable("CoreMLExecutionProvider is not available")

        try:
            _COREML_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            session_options = None
            if _coreml_strict_enabled():
                session_options = ort.SessionOptions()
                session_options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = ort.InferenceSession(
                str(model_path),
                sess_options=session_options,
                providers=self.provider_config()["providers"],
            )
            if _coreml_strict_enabled():
                session.disable_fallback()
            return session
        except Exception as exc:
            raise OcrBackendUnavailable(f"CoreML rec session creation failed: {exc}") from exc

    def _validate_session_shape(self) -> None:
        inputs = self.session.get_inputs()
        if not inputs:
            raise OcrBackendUnavailable("CoreML rec session has no inputs")
        shape = list(inputs[0].shape)
        if len(shape) != 4:
            raise OcrBackendUnavailable(f"CoreML rec input rank must be 4, got {shape}")
        expected = _COREML_INPUT_SHAPE
        # The bundled server-rec ONNX advertises symbolic batch and width dims,
        # but we still feed a fixed [1, 3, 48, 320] tensor for CoreML caching.
        for pos, actual_dim in enumerate(shape):
            expected_dim = expected[pos]
            try:
                actual_int = int(actual_dim)
            except (TypeError, ValueError) as exc:
                if pos in {0, 3}:
                    continue
                raise OcrBackendUnavailable(
                    f"CoreML rec input shape {shape} is incompatible with {list(expected)}"
                ) from exc
            if actual_int != expected_dim:
                raise OcrBackendUnavailable(
                    f"CoreML rec input shape {shape} is incompatible with {list(expected)}"
                )

    def recognize(self, crop: np.ndarray) -> list[OcrToken]:
        if crop.size == 0:
            return []
        h, w = crop.shape[:2]
        input_tensor = _preprocess_rec_crop(crop)
        try:
            outputs = self.session.run(None, {self.input_name: input_tensor})
        except Exception as exc:
            raise OcrBackendUnavailable(f"CoreML rec run failed: {exc}") from exc
        if not outputs:
            raise OcrBackendUnavailable("CoreML rec returned no outputs")

        text, confidence = _decode_ctc_output(outputs[0], self.characters or [])
        if not text:
            return []
        return [OcrToken(text=text, confidence=confidence, bbox=(0, 0, int(w), int(h)))]


def _find_coreml_rec_model() -> Path | None:
    for key in ("POKEMON_RECORDER_OCR_COREML_REC_MODEL", "POKEMON_RECORDER_OCR_REC_MODEL"):
        value = os.environ.get(key)
        if value:
            return Path(value)
    fallback = Path(".omc/models/ch_PP-OCRv4_rec_server_infer.onnx")
    return fallback if fallback.exists() else None


def _find_coreml_rec_keys() -> Path | None:
    for key in ("POKEMON_RECORDER_OCR_COREML_REC_KEYS", "POKEMON_RECORDER_OCR_REC_KEYS"):
        value = os.environ.get(key)
        if value:
            return Path(value)
    fallback = Path(".omc/models/ch_dict.txt")
    return fallback if fallback.exists() else None


def _load_ctc_characters(path: Path) -> list[str]:
    if not path.exists():
        raise OcrBackendUnavailable(f"CoreML rec keys not found: {path}")
    characters = ["blank"]
    with path.open("r", encoding="utf-8") as handle:
        characters.extend(line.rstrip("\r\n") for line in handle)
    characters.append(" ")
    return characters


def _preprocess_rec_crop(crop: np.ndarray) -> np.ndarray:
    import cv2

    img_c, img_h, img_w = _COREML_INPUT_SHAPE[1:]
    if crop.ndim != 3 or crop.shape[2] != img_c:
        raise OcrBackendUnavailable(f"CoreML rec expects an HxWx{img_c} crop")
    h, w = crop.shape[:2]
    if h <= 0 or w <= 0:
        raise OcrBackendUnavailable("CoreML rec received an empty crop")

    ratio = w / float(h)
    resized_w = min(img_w, max(1, int(np.ceil(img_h * ratio))))
    resized = cv2.resize(crop, (resized_w, img_h))
    resized = resized.astype("float32").transpose((2, 0, 1)) / 255.0
    resized -= 0.5
    resized /= 0.5

    padded = np.zeros((img_c, img_h, img_w), dtype=np.float32)
    padded[:, :, :resized_w] = resized
    return padded[np.newaxis, :]


def _decode_ctc_output(preds: np.ndarray, characters: list[str]) -> tuple[str, float]:
    if preds.ndim != 3:
        raise OcrBackendUnavailable(f"CoreML rec output rank must be 3, got {preds.shape}")
    if not characters:
        raise OcrBackendUnavailable("CoreML rec character dictionary is empty")
    if preds.shape[0] < 1:
        return "", 0.0

    pred = preds[0]
    indexes = pred.argmax(axis=1)
    probs = pred.max(axis=1)
    selected_chars: list[str] = []
    selected_probs: list[float] = []
    previous = None
    for idx, prob in zip(indexes, probs, strict=False):
        idx_int = int(idx)
        if idx_int == previous:
            previous = idx_int
            continue
        previous = idx_int
        if idx_int == 0:
            continue
        if idx_int >= len(characters):
            raise OcrBackendUnavailable(
                f"CoreML rec class index {idx_int} exceeds dictionary size {len(characters)}"
            )
        selected_chars.append(characters[idx_int])
        selected_probs.append(float(prob))
    if not selected_chars:
        return "", 0.0
    return "".join(selected_chars), float(np.mean(selected_probs))


def _enabled_coreml_kinds() -> set[OcrCropKind]:
    raw = os.environ.get(_COREML_KINDS_ENV)
    if raw is None:
        return set(_COREML_DEFAULT_KINDS)
    if raw.strip().lower() in {"", "none", "off", "0"}:
        return set()
    if raw.strip().lower() == "all":
        return set(_COREML_ELIGIBLE_KINDS)

    enabled: set[OcrCropKind] = set()
    for value in raw.split(","):
        kind = value.strip()
        if kind in _COREML_ELIGIBLE_KINDS:
            enabled.add(kind)  # type: ignore[arg-type]
        elif kind:
            log.warning("Ignoring unsupported CoreML OCR crop kind: %s", kind)
    return enabled


def _coreml_strict_enabled() -> bool:
    return os.environ.get(_COREML_STRICT_ENV, "").strip().lower() in {"1", "true", "yes", "on"}

# ---------------------------------------------------------------------------
# UI layout — viewport-relative fractional coordinates (x_frac, y_frac, w_frac, h_frac).
# All values are fractions of the *game viewport* rectangle (not the full frame).
# Values were derived from the reference VGC doubles Bilibili livestream
# (852×480 source, game viewport ~631×400).
# Placeholders — calibrate via anchor authoring once reference video is labelled.
# ---------------------------------------------------------------------------

UI_LAYOUT: dict[str, tuple[float, float, float, float]] = {
    # Active slots (opponent's Pokemon at top, player's at bottom in doubles)
    "hp_bar_player1_active": (0.05, 0.05, 0.30, 0.10),
    "hp_bar_player2_active": (0.55, 0.05, 0.30, 0.10),
    # Ally slots (second active Pokemon per side)
    "hp_bar_player1_ally": (0.05, 0.78, 0.30, 0.10),
    "hp_bar_player2_ally": (0.55, 0.78, 0.30, 0.10),
    # Move panel (bottom-right quadrant)
    "move_panel_edge": (0.65, 0.78, 0.35, 0.22),
    # Damage number overlay (centre of field)
    "damage_overlay": (0.30, 0.40, 0.40, 0.15),
    # Pokemon nameplates
    "pokemon_nameplate_player1": (0.05, 0.02, 0.30, 0.06),
    "pokemon_nameplate_player2": (0.55, 0.02, 0.30, 0.06),
    # Battle result banner (win/loss screen)
    "result_banner": (0.10, 0.30, 0.80, 0.40),
    # Transient weather/terrain/mega announcement strip near the upper-left.
    "weather_hud": (0.02, 0.12, 0.55, 0.16),
}

# Aliases: keep legacy keys pointing to the "active" bars so existing callers
# (e.g. ``crop_hp_bar(frame, "player1")``) still work.
UI_LAYOUT["hp_bar_player1"] = UI_LAYOUT["hp_bar_player1_active"]
UI_LAYOUT["hp_bar_player2"] = UI_LAYOUT["hp_bar_player2_active"]

# Anchor bboxes are authored tight to the glyphs in scripts/anchors.toml.
# crop_pokemon_name expands them by this many pixels on each side so the rec
# model has background margin to lock character edges. See ocr.py docstring.
NAME_CROP_PAD = 6


# ---------------------------------------------------------------------------
# Coordinate helpers
# ---------------------------------------------------------------------------


def _to_pixels(
    frame_shape: tuple[int, int, int],
    viewport: tuple[int, int, int, int],
    frac: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    """Convert fractional viewport-relative coords to absolute frame pixel coords.

    Parameters
    ----------
    frame_shape:
        ``(H, W, C)`` shape of the full frame array.
    viewport:
        ``(vx, vy, vw, vh)`` — game viewport in absolute frame pixels.
    frac:
        ``(x_frac, y_frac, w_frac, h_frac)`` — coordinates relative to viewport.

    Returns
    -------
    ``(x, y, w, h)`` in absolute frame pixels, clipped to frame bounds.
    """
    fh, fw = frame_shape[:2]
    vx, vy, vw, vh = viewport
    xf, yf, wf, hf = frac

    x = vx + int(xf * vw)
    y = vy + int(yf * vh)
    w = max(1, int(wf * vw))
    h = max(1, int(hf * vh))

    # Clip to frame bounds
    x = int(np.clip(x, 0, fw - 1))
    y = int(np.clip(y, 0, fh - 1))
    w = int(np.clip(w, 1, fw - x))
    h = int(np.clip(h, 1, fh - y))
    return (x, y, w, h)


# ---------------------------------------------------------------------------
# Bbox conversion helper
# ---------------------------------------------------------------------------


def _bbox_to_xywh(bbox_pts) -> tuple[int, int, int, int]:
    """Convert RapidOCR bbox (4 corner points) to ``(x, y, w, h)``."""
    try:
        pts = np.array(bbox_pts, dtype=float)
        x = int(pts[:, 0].min())
        y = int(pts[:, 1].min())
        w = int(pts[:, 0].max()) - x
        h = int(pts[:, 1].max()) - y
        return (x, y, w, h)
    except Exception:
        return (0, 0, 0, 0)


# ---------------------------------------------------------------------------
# CoreML provider injection (Apple Silicon)
# ---------------------------------------------------------------------------


def _try_inject_coreml_provider() -> bool:
    """Patch ``onnxruntime.InferenceSession`` to insert CoreML EP ahead of CPU.

    rapidocr_onnxruntime 1.4.x hardcodes the provider list to
    [CPU/CUDA/DirectML]; this is the only seam to add CoreML on Apple Silicon.
    """
    try:
        import onnxruntime as ort
    except ImportError:
        return False

    if "CoreMLExecutionProvider" not in ort.get_available_providers():
        return False

    # Process-global side effect: this rebinds ort.InferenceSession for every
    # consumer in the interpreter, not just RapidOCR. Idempotent — guarded by
    # _patched flag and an identity check so re-imports don't double-wrap.
    if getattr(_try_inject_coreml_provider, "_patched", False):
        return True

    _orig_session = ort.InferenceSession

    def _patched_session(*args, **kwargs):
        providers = kwargs.get("providers")
        if providers is None:
            kwargs["providers"] = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        else:
            normalized = [
                p[0] if isinstance(p, tuple) else p for p in providers
            ]
            if "CoreMLExecutionProvider" not in normalized:
                kwargs["providers"] = ["CoreMLExecutionProvider"] + list(providers)
        return _orig_session(*args, **kwargs)

    _patched_session._orig_session = _orig_session  # type: ignore[attr-defined]
    ort.InferenceSession = _patched_session  # type: ignore[assignment]
    _try_inject_coreml_provider._patched = True  # type: ignore[attr-defined]
    return True


# ---------------------------------------------------------------------------
# Singleton engine
# ---------------------------------------------------------------------------

_engine_singleton: "OcrEngine | None" = None


class OcrEngine:
    """Singleton RapidOCR wrapper.

    Single-threaded MVP — do NOT call ``recognize`` from multiple threads.

    Opt-in env vars read at first model load:

    * ``POKEMON_RECORDER_OCR_COREML=1`` — CoreML EP on Apple Silicon (CPU fallback).
    * ``POKEMON_RECORDER_OCR_UPSAMPLE`` — float scale applied to every crop.
    * ``POKEMON_RECORDER_OCR_REC_MODEL`` — path to a custom rec ONNX.
    * ``POKEMON_RECORDER_OCR_REC_KEYS`` — char dict path (required for server-tier
      rec models that don't embed the dict in the ONNX graph).
    """

    _model = None

    def __new__(cls) -> "OcrEngine":
        global _engine_singleton
        if _engine_singleton is None:
            instance = super().__new__(cls)
            instance._model = None
            instance._coreml_backend = None
            instance._coreml_fallback_reasons = {}
            _engine_singleton = instance
        return _engine_singleton

    def _load_model(self):
        """Lazy-load RapidOCR on first use."""
        if self._model is None:
            if os.environ.get("POKEMON_RECORDER_OCR_COREML") == "1":
                _try_inject_coreml_provider()
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            kwargs: dict = {}
            rec_path = os.environ.get("POKEMON_RECORDER_OCR_REC_MODEL")
            if rec_path:
                kwargs["rec_model_path"] = rec_path
                # Server-tier rec models don't embed the character list in the
                # ONNX graph, so the caller must provide a dict file alongside.
                rec_keys = os.environ.get("POKEMON_RECORDER_OCR_REC_KEYS")
                if rec_keys:
                    kwargs["rec_keys_path"] = rec_keys
            self._model = RapidOCR(**kwargs) if kwargs else RapidOCR()
        return self._model

    def _load_coreml_backend(self) -> CoreMlRecBackend:
        if self._coreml_backend is None:
            self._coreml_backend = CoreMlRecBackend()
        return self._coreml_backend

    def _warn_coreml_fallback(self, reason: str) -> None:
        count = self._coreml_fallback_reasons.get(reason, 0) + 1
        self._coreml_fallback_reasons[reason] = count
        if count == 1:
            log.warning("CoreML OCR backend unavailable; falling back to CPU RapidOCR: %s", reason)

    def recognize(
        self,
        crop: np.ndarray,
        kind: OcrCropKind = "generic",
    ) -> list[OcrToken]:
        """Run OCR on *crop* and return a list of :class:`OcrToken`.

        WARNING: Not thread-safe. Call only from the main pipeline thread.
        """
        if (
            os.environ.get(_COREML_BACKEND_ENV) == _COREML_BACKEND_VALUE
            and kind in _enabled_coreml_kinds()
        ):
            try:
                return self._load_coreml_backend().recognize(crop)
            except OcrBackendUnavailable as exc:
                if _coreml_strict_enabled():
                    raise
                self._warn_coreml_fallback(str(exc))

        return self._recognize_cpu(crop)

    def _recognize_cpu(self, crop: np.ndarray) -> list[OcrToken]:
        """Run the existing RapidOCR CPU path."""
        # Do NOT use pytesseract or paddleocr here.
        model = self._load_model()
        scale_str = os.environ.get("POKEMON_RECORDER_OCR_UPSAMPLE")
        if scale_str:
            try:
                scale = float(scale_str)
            except (ValueError, TypeError):
                log.warning("Ignoring invalid POKEMON_RECORDER_OCR_UPSAMPLE=%r", scale_str)
                scale = 1.0
            if scale > 1.0:
                import cv2
                h, w = crop.shape[:2]
                crop = cv2.resize(
                    crop,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_CUBIC,
                )
        result, _elapse = model(crop)
        if not result:
            return []
        tokens: list[OcrToken] = []
        for entry in result:
            if len(entry) < 3:
                continue
            bbox_pts, text, confidence = entry[0], entry[1], entry[2]
            tokens.append(
                OcrToken(
                    text=str(text),
                    confidence=float(confidence),
                    bbox=_bbox_to_xywh(bbox_pts),
                )
            )
        return tokens

    def recognize_batch(
        self,
        crops: list[np.ndarray],
        kinds: list[OcrCropKind] | None = None,
    ) -> list[list[OcrToken]]:
        """Run OCR on each crop in *crops* and return one list per crop.

        RapidOCR's batch API is unstable across versions; serial loop preserves
        correctness.  Optimize if profiling shows a bottleneck.
        """
        if kinds is None:
            kinds = ["generic"] * len(crops)
        if len(kinds) != len(crops):
            raise ValueError("recognize_batch kinds length must match crops length")
        return [self.recognize(crop, kind=kind) for crop, kind in zip(crops, kinds, strict=True)]


# ---------------------------------------------------------------------------
# Crop helpers
# ---------------------------------------------------------------------------


def _safe_crop(
    frame: np.ndarray, x: int, y: int, w: int, h: int
) -> np.ndarray:
    """Crop *frame* at ``(x, y, w, h)``, clipping to frame bounds."""
    fh, fw = frame.shape[:2]
    x1 = int(np.clip(x, 0, fw))
    y1 = int(np.clip(y, 0, fh))
    x2 = int(np.clip(x + w, 0, fw))
    y2 = int(np.clip(y + h, 0, fh))
    return frame[y1:y2, x1:x2]


def _resolve_viewport(
    frame: np.ndarray, viewport: tuple[int, int, int, int] | None
) -> tuple[int, int, int, int]:
    """Return *viewport* if given, else infer it via ``find_game_viewport``."""
    if viewport is not None:
        return viewport
    # Lazy import to avoid circular dependency at module load time.
    from pokemon_recorder.pipeline.viewport import find_game_viewport

    return find_game_viewport(frame)


def crop_hp_bar(
    frame: np.ndarray,
    side: str,
    viewport: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop the HP bar region for *side* (``'player1'`` or ``'player2'``).

    Delegates to ``crop_combined_hp``.  *viewport* is accepted for
    back-compat but ignored when the anchor is present.
    """
    # Delegate to anchor-driven combined HP crop
    return crop_combined_hp(frame, side)  # type: ignore[arg-type]


def crop_move_box(
    frame: np.ndarray,
    slot: int = 0,
    viewport: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop the move-panel / turn-banner region.

    Deprecated: delegates to ``crop_turn_banner`` which uses the
    ``turn_banner`` anchor (the actual source of move text in this UI).
    *slot* and *viewport* accepted for back-compat; ignored when anchor present.
    """
    return crop_turn_banner(frame)


def crop_damage_overlay(
    frame: np.ndarray,
    viewport: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop the damage overlay / turn-banner region.

    Deprecated: delegates to ``crop_turn_banner``.
    *viewport* accepted for back-compat; ignored when anchor present.
    """
    return crop_turn_banner(frame)


def crop_pokemon_nameplate(
    frame: np.ndarray,
    side: str,
    viewport: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Crop the Pokemon nameplate for *side* (``'player1'`` or ``'player2'``).

    Deprecated: delegates to ``crop_combined_hp`` which uses the anchor
    ``hp_bar_{side}``.  *viewport* accepted for back-compat.
    """
    return crop_combined_hp(frame, side)  # type: ignore[arg-type]


def crop_result_banner(
    frame: np.ndarray,
    viewport: tuple[int, int, int, int] | None = None,
    kind: Literal["win", "lose", "auto"] = "auto",
) -> np.ndarray:
    """Crop the battle-result banner region.

    *kind* selects ``result_win`` or ``result_lose`` anchor.  ``"auto"``
    returns the ``result_win`` crop (both anchors cover similar regions;
    pipeline OCRs the result and looks for win/lose keywords anyway).
    Falls back to viewport-fractional ``result_banner`` when anchor absent.
    """
    if kind == "lose":
        anchor_label = "result_lose"
    else:
        anchor_label = "result_win"

    bbox = _resolve_bbox(anchor_label, frame, viewport)
    x, y, w, h = bbox
    return _safe_crop(frame, x, y, w, h)


# ---------------------------------------------------------------------------
# v0.3 anchor-driven crop helpers
# ---------------------------------------------------------------------------


def _resolve_bbox(
    label: str,
    frame: np.ndarray,
    viewport: tuple[int, int, int, int] | None = None,
) -> tuple[int, int, int, int]:
    """Return absolute pixel bbox for *label*.

    Priority:
    1. ``anchor_layout.get_anchor(label)`` — authored anchors from anchors.toml.
    2. ``UI_LAYOUT[label]`` converted via ``_to_pixels`` (viewport-fractional fallback).
    3. ``UI_LAYOUT["result_banner"]`` for result_* labels when neither anchor is present.
    """
    from pokemon_recorder.pipeline.anchor_layout import get_anchor

    anchor = get_anchor(label)
    if anchor is not None:
        x, y, w, h = anchor
        fh, fw = frame.shape[:2]
        if x < fw and y < fh and x + w > 0 and y + h > 0:
            return anchor

    # Viewport-fractional fallback
    # Map result_win / result_lose to legacy result_banner key
    fallback_key = label
    if label in ("result_win", "result_lose"):
        fallback_key = "result_banner"

    if fallback_key in UI_LAYOUT:
        frac = UI_LAYOUT[fallback_key]
        vp = _resolve_viewport(frame, viewport)
        return _to_pixels(frame.shape, vp, frac)

    # Last resort: whole frame
    fh, fw = frame.shape[:2]
    log.warning("No anchor or UI_LAYOUT entry for label %r; using full frame.", label)
    return (0, 0, fw, fh)


def crop_turn_banner(frame: np.ndarray) -> np.ndarray:
    """Crop the turn-announcement banner (anchor ``turn_banner``).

    Primary source for move name + damage text.  Replaces ``crop_move_box``
    and ``crop_damage_overlay`` as the canonical move-text region.

    v0.6.3 (defense in depth):
    1. **Geometric trim** — when ``move_panel_edge`` exists and lies inside
       the banner bbox, truncate the crop's width at the panel's left edge.
       This removes the high-confidence overlap zone where the player's
       4-move list bleeds into banner OCR.
    2. **Token-level filter** — additionally, ``turn_extractor`` OCRs the
       move-panel separately and subtracts its visible moves from
       banner-detected moves (handles cases where the trim isn't enough).

    The trim alone caused some real announcements (e.g. ``精神强念`` centered
    in banner extending past the trim point) to be lost.  Combined with the
    panel filter, the panel filter recovers any panel-noise the trim missed
    while the trim removes the bulk of the noise sources up front.
    """
    from pokemon_recorder.pipeline.anchor_layout import get_anchor

    x, y, w, h = _resolve_bbox("turn_banner", frame)
    move_panel = get_anchor("move_panel_edge")
    if move_panel is not None:
        mp_left = move_panel[0]
        if x < mp_left < x + w:
            w = max(1, mp_left - x)
    return _safe_crop(frame, x, y, w, h)


def crop_move_panel(frame: np.ndarray) -> np.ndarray:
    """Crop the move-selection panel (anchor ``move_panel_edge``).

    During the move-selection screen this region shows the active Pokemon's
    4 known moves stacked vertically.  OCR'ing this region separately gives
    a "panel-visible moves" set that ``extract_turns`` subtracts from
    ``turn_banner``-detected moves to suppress geometry-overlap noise.

    v0.6.2: the user's ``move_panel_edge`` anchor is the panel's right-edge
    marker (~218 px wide); actual move names render to its left.  Expand the
    crop leftward by ~200 px so OCR sees the move-name text inside the panel.
    """
    x, y, w, h = _resolve_bbox("move_panel_edge", frame)
    expand_left = 200
    x_new = max(0, x - expand_left)
    w_new = w + (x - x_new)
    return _safe_crop(frame, x_new, y, w_new, h)


def crop_weather_hud(frame: np.ndarray) -> np.ndarray:
    """Crop the weather/terrain/mega trigger overlay region (anchor ``weather_hud``).

    Pokemon Champions renders weather and terrain *change events* — including
    the attribution chip (e.g. ``大嘴鸥的 / 降雨``) and announcement banner
    (e.g. ``开始下雨了！``) — in this region for ~1–2 seconds when the state
    changes.  No-op for frames that aren't transitioning.

    Falls back to a viewport-fractional approximation when the anchor is
    absent (some legacy profiles will not have authored ``weather_hud``).
    """
    x, y, w, h = _resolve_bbox("weather_hud", frame)
    return _safe_crop(frame, x, y, w, h)


def crop_combined_hp(
    frame: np.ndarray,
    side: Literal["player1", "player2"],
) -> np.ndarray:
    """Crop the COMBINED HP region for *side*.

    Uses anchor ``hp_bar_player1`` (bottom-left, y≈348) or
    ``hp_bar_player2`` (top-right, y≈36).  The returned crop contains
    both active + ally HP bars stacked vertically.

    v0.6 overlap fixes:
    - player2: top 10 px skipped to exclude the centre-top timer band
      (hp_bar_player2 bbox y≈36 overlaps timer at y≈30–50).
    - player1: top 5 px skipped to separate from the turn_banner region
      (hp_bar_player1 y≈348 overlaps turn_banner bottom edge at y≈348–386).
    """
    label = f"hp_bar_{side}"
    x, y, w, h = _resolve_bbox(label, frame)
    if side == "player2":
        trim = 10
    else:  # player1
        trim = 5
    # Guard: never trim more than half the height
    trim = min(trim, h // 2)
    return _safe_crop(frame, x, y + trim, w, h - trim)


def crop_hp_row(
    frame: np.ndarray,
    side: Literal["player1", "player2"],
    slot: Literal["active", "ally"],
) -> np.ndarray:
    """Crop one HP row from the combined region.

    Splits ``crop_combined_hp`` vertically:
    - ``slot="active"`` → top half (the leading active Pokemon).
    - ``slot="ally"``   → bottom half (the ally Pokemon).
    """
    label = f"hp_bar_{side}"
    x, y, w, h = _resolve_bbox(label, frame)
    half_h = max(1, h // 2)
    if slot == "active":
        return _safe_crop(frame, x, y, w, half_h)
    else:
        return _safe_crop(frame, x, y + half_h, w, h - half_h)


def crop_pokemon_name(
    frame: np.ndarray,
    side: Literal["player1", "player2"],
    slot: Literal["active", "ally"],
) -> np.ndarray:
    """Crop the Pokemon-name-only sub-region.

    Prefers a per-slot authored anchor (``pokemon_name_<side>_<slot>``) so the
    OCR sees only the name characters, without timer/HP/ability noise that
    confuses the rec model on similar-shape Chinese characters.

    Fallback: the leftmost ~40% of the corresponding hp_row.  This is wider
    than the typical name region but still drops the right-side HP digits and
    timer overlay that drove most of the cross-character OCR errors.
    """
    from pokemon_recorder.pipeline.anchor_layout import get_anchor

    anchor = get_anchor(f"pokemon_name_{side}_{slot}")
    if anchor is not None:
        x, y, w, h = anchor
        # Authored bboxes are typically traced tight to the glyphs.
        # OCR rec models need a few pixels of background margin to lock onto
        # character edges, so expand by NAME_CROP_PAD on each side.
        # Empirically: pad=6 turns 0/4 hits into 4/4 on 852x480 livestream
        # frames; pad=12 starts pulling in adjacent HP digits.
        pad = NAME_CROP_PAD
        return _safe_crop(frame, x - pad, y - pad, w + 2 * pad, h + 2 * pad)

    row = crop_hp_row(frame, side, slot)
    h, w = row.shape[:2]
    return row[:, : max(1, int(w * 0.4))]
