#!/usr/bin/env python3
"""Benchmark CPU RapidOCR against the optional CoreML recognition backend."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

from pokemon_recorder.pipeline import ingest
from pokemon_recorder.pipeline.ocr import (
    CoreMlRecBackend,
    OcrBackendUnavailable,
    OcrCropKind,
    OcrEngine,
    OcrToken,
    crop_move_panel,
    crop_pokemon_name,
    crop_turn_banner,
)
from pokemon_recorder.pipeline.token_classifier import classify_token
from pokemon_recorder.pipeline.turn_extractor import (
    _MOVE_FUZZY_THRESHOLD,
    _POKEMON_FUZZY_THRESHOLD,
)

BENCHMARK_KINDS: tuple[OcrCropKind, ...] = (
    "pokemon_name",
    "turn_banner",
    "move_panel",
)


@dataclass(frozen=True)
class CropCase:
    kind: OcrCropKind
    crop: Any
    path: str | None = None
    frame: int | None = None


def _token_to_dict(token: OcrToken) -> dict[str, Any]:
    return {
        "text": token.text,
        "confidence": token.confidence,
        "bbox": list(token.bbox),
    }


def _canonical(tokens: list[OcrToken]) -> list[str]:
    canonical: list[str] = []
    for token in tokens:
        _kind, value, _score = classify_token(
            token.text,
            pokemon_threshold=_POKEMON_FUZZY_THRESHOLD,
            move_threshold=_MOVE_FUZZY_THRESHOLD,
        )
        if value:
            canonical.append(value)
    return canonical


def _run_cpu(engine: OcrEngine, crop) -> dict[str, Any]:
    start = time.perf_counter()
    tokens = engine.recognize(crop, kind="generic")
    latency = (time.perf_counter() - start) * 1000.0
    return {
        "status": "ok",
        "tokens": [_token_to_dict(token) for token in tokens],
        "canonical": _canonical(tokens),
        "latency_ms": latency,
    }


def _run_coreml(backend: CoreMlRecBackend | None, crop) -> dict[str, Any]:
    if backend is None:
        return {
            "status": "unavailable",
            "tokens": [],
            "canonical": [],
            "latency_ms": None,
            "error": "CoreML backend unavailable at startup",
        }
    start = time.perf_counter()
    try:
        tokens = backend.recognize(crop)
    except OcrBackendUnavailable as exc:
        return {
            "status": "unavailable",
            "tokens": [],
            "canonical": [],
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "error": str(exc),
        }
    except Exception as exc:  # pragma: no cover - defensive script boundary
        return {
            "status": "error",
            "tokens": [],
            "canonical": [],
            "latency_ms": (time.perf_counter() - start) * 1000.0,
            "error": str(exc),
        }
    latency = (time.perf_counter() - start) * 1000.0
    return {
        "status": "ok",
        "tokens": [_token_to_dict(token) for token in tokens],
        "canonical": _canonical(tokens),
        "latency_ms": latency,
        "error": None,
    }


def _load_labels(crop_dir: Path | None) -> dict[str, Any]:
    if crop_dir is None:
        return {}
    path = crop_dir / "labels.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _path_fingerprint(path_value: str | None) -> dict[str, Any] | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if not path.exists():
        return {"path": path_value, "exists": False}
    stat = path.stat()
    return {
        "path": path_value,
        "exists": True,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _label_match(label: Any, cpu: dict[str, Any], coreml: dict[str, Any]) -> bool | None:
    if not label:
        return None
    expected = label.get("expected_canonical") or label.get("expected_text")
    if expected is None:
        return None
    if isinstance(expected, str):
        expected_values = [expected]
    else:
        expected_values = list(expected)
    if label.get("expected_canonical") is not None:
        return coreml["canonical"] == expected_values
    texts = [token["text"] for token in coreml["tokens"]]
    return texts == expected_values


def _canonical_equal(cpu: dict[str, Any], coreml: dict[str, Any]) -> bool:
    cpu_values = cpu["canonical"]
    coreml_values = coreml["canonical"]
    return bool(cpu_values or coreml_values) and cpu_values == coreml_values


def _load_crop_dir(crop_dir: Path, max_samples: int) -> list[CropCase]:
    cases: list[CropCase] = []
    for kind in BENCHMARK_KINDS:
        kind_dir = crop_dir / kind
        if not kind_dir.exists():
            continue
        count = 0
        for path in sorted(kind_dir.glob("*.png")):
            if count >= max_samples:
                break
            crop = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if crop is None:
                continue
            rel = path.relative_to(crop_dir).as_posix()
            cases.append(CropCase(kind=kind, crop=crop, path=rel))
            count += 1
    return cases


def _load_video(video: Path, target_fps: float, max_samples: int) -> list[CropCase]:
    cases: list[CropCase] = []
    counts = {kind: 0 for kind in BENCHMARK_KINDS}
    for frame_idx, _ts, bgr in ingest.iter_frames(video, target_fps=target_fps):
        frame_cases = [
            CropCase("pokemon_name", crop_pokemon_name(bgr, "player1", "active"), frame=frame_idx),
            CropCase("pokemon_name", crop_pokemon_name(bgr, "player2", "active"), frame=frame_idx),
            CropCase("turn_banner", crop_turn_banner(bgr), frame=frame_idx),
            CropCase("move_panel", crop_move_panel(bgr), frame=frame_idx),
        ]
        for case in frame_cases:
            if counts[case.kind] >= max_samples:
                continue
            cases.append(case)
            counts[case.kind] += 1
        if all(count >= max_samples for count in counts.values()):
            break
    return cases


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: dict[str, dict[str, Any]] = {}
    for kind in BENCHMARK_KINDS:
        kind_results = [r for r in results if r["kind"] == kind]
        if not kind_results:
            continue
        ok_results = [r for r in kind_results if r["coreml"]["status"] == "ok"]
        canonical_matches = [
            r for r in ok_results if r["parity"]["canonical_equal"] is True
        ]
        classified_results = [
            r
            for r in ok_results
            if r["cpu"]["canonical"] or r["coreml"]["canonical"]
        ]
        classified_matches = [
            r for r in classified_results if r["parity"]["canonical_equal"] is True
        ]
        errors = [r for r in kind_results if r["coreml"]["status"] in {"error", "unavailable"}]
        by_kind[kind] = {
            "total": len(kind_results),
            "coreml_ok": len(ok_results),
            "coreml_errors": len(errors),
            "canonical_matches": len(canonical_matches),
            "canonical_parity_rate": (
                len(canonical_matches) / len(ok_results) if ok_results else 0.0
            ),
            "classified_total": len(classified_results),
            "classified_matches": len(classified_matches),
            "classified_canonical_parity_rate": (
                len(classified_matches) / len(classified_results)
                if classified_results
                else 0.0
            ),
        }
    return {
        "total": len(results),
        "by_kind": by_kind,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--crop-dir", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-fps", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--allow-unavailable", action="store_true")
    args = parser.parse_args()

    previous_backend = os.environ.pop("POKEMON_RECORDER_OCR_BACKEND", None)
    try:
        cpu_engine = OcrEngine()
    finally:
        if previous_backend is not None:
            os.environ["POKEMON_RECORDER_OCR_BACKEND"] = previous_backend

    try:
        coreml_backend = CoreMlRecBackend()
        coreml_startup_error = None
        coreml_session_providers = coreml_backend.session.get_providers()
    except OcrBackendUnavailable as exc:
        coreml_backend = None
        coreml_startup_error = str(exc)
        coreml_session_providers = []

    if args.crop_dir:
        cases = _load_crop_dir(args.crop_dir, args.max_samples)
        labels = _load_labels(args.crop_dir)
        corpus = {"type": "crop_dir", "path": str(args.crop_dir)}
    else:
        cases = _load_video(args.video, args.target_fps, args.max_samples)
        labels = {}
        corpus = {
            "type": "video",
            "path": str(args.video),
            "target_fps": args.target_fps,
            "max_samples": args.max_samples,
        }

    results: list[dict[str, Any]] = []
    for case in cases:
        cpu = _run_cpu(cpu_engine, case.crop)
        coreml = _run_coreml(coreml_backend, case.crop)
        label = labels.get(case.path or "", None)
        results.append(
            {
                "path": case.path,
                "frame": case.frame,
                "kind": case.kind,
                "cpu": cpu,
                "coreml": coreml,
                "parity": {
                    "raw_equal": [t["text"] for t in cpu["tokens"]]
                    == [t["text"] for t in coreml["tokens"]],
                    "canonical_equal": _canonical_equal(cpu, coreml),
                    "canonical_both_empty": not cpu["canonical"] and not coreml["canonical"],
                    "label_match": _label_match(label, cpu, coreml),
                },
            }
        )

    artifact_paths = CoreMlRecBackend.artifact_paths()
    payload = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "artifact_paths": artifact_paths,
        "artifact_fingerprints": {
            name: _path_fingerprint(path)
            for name, path in artifact_paths.items()
        },
        "provider_options": CoreMlRecBackend.provider_config(),
        "coreml_session_providers": coreml_session_providers,
        "coreml_startup_error": coreml_startup_error,
        "corpus": corpus,
        "summary": _summarize(results),
        "results": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if coreml_startup_error and not args.allow_unavailable:
        return 2
    if any(r["coreml"]["status"] in {"error", "unavailable"} for r in results):
        return 3 if not args.allow_unavailable else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
