"""Tests for the CoreML OCR benchmark parity helpers."""

from __future__ import annotations


def test_benchmark_canonical_uses_online_recognition_thresholds() -> None:
    """Benchmark canonicalization matches turn extraction's fuzzy thresholds."""
    from pokemon_recorder.pipeline.ocr import OcrToken
    from scripts.benchmark_coreml_ocr import _canonical

    tokens = [
        OcrToken("班基拉", 0.9, (0, 0, 10, 10)),
        OcrToken("拍击", 0.9, (0, 0, 10, 10)),
    ]

    assert _canonical(tokens) == ["班基拉斯", "拍击"]
