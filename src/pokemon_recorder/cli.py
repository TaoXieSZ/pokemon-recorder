"""CLI entrypoint — full pipeline wiring.

Usage::

    python -m pokemon_recorder path/to/video.mp4 [--out data/reports]
        [--target-fps 4.0] [--max-duration-seconds 7200] [--force] [--verbose]
        [--viewport X,Y,W,H] [--game-turn-window SECS]

Exit codes:
    0  success (or no battles detected)
    1  unhandled exception
    2  video exceeds --max-duration-seconds (use --force to override)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``pokemon-recorder`` command."""
    parser = argparse.ArgumentParser(
        prog="pokemon-recorder",
        description="Extract structured battle data from a Pokemon replay video.",
    )
    parser.add_argument(
        "video",
        metavar="VIDEO",
        help="Path to the source video file.",
    )
    parser.add_argument(
        "--out",
        default="data/reports",
        metavar="DIR",
        help="Output directory for JSON/Markdown reports (default: data/reports).",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=4.0,
        metavar="FPS",
        help="Sub-sampling rate for frame extraction (default: 4.0). "
        "Use --target-fps 2 to reduce OCR wall-clock time.",
    )
    parser.add_argument(
        "--max-duration-seconds",
        type=int,
        default=7200,
        metavar="SECS",
        help="Refuse to process videos longer than this (default: 7200 = 2 h). "
        "Use --force to override.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Override the --max-duration-seconds guard.",
    )
    parser.add_argument(
        "--viewport",
        default=None,
        metavar="X,Y,W,H",
        help="Override game viewport as 'x,y,w,h' pixels (e.g. '0,30,631,400'). "
        "Bypasses the Bilibili heuristic. You can also set POKEMON_RECORDER_VIEWPORT env.",
    )
    parser.add_argument(
        "--game-turn-window",
        type=float,
        default=2.0,
        metavar="SECS",
        help="Time window in seconds used to group actions into game turns (default: 2.0).",
    )
    parser.add_argument(
        "--ocr-dense-fps",
        type=float,
        default=4.0,
        metavar="FPS",
        help="Dense OCR sampling rate inside detected turn windows; must be >= 1.0 "
        "(default: 4.0). "
        "Lower values improve speed at possible recall cost.",
    )
    parser.add_argument(
        "--end-seconds",
        type=float,
        default=None,
        metavar="SECS",
        help="Stop processing after this many seconds of video (Pass 1 ends early). "
        "Useful for iterative debugging on long inputs.",
    )
    parser.add_argument(
        "--debug-ocr-crops",
        default=None,
        metavar="DIR",
        help="Dump OCR crops (turn_banner, result_banner, pokemon_name, "
        "move_panel) plus per-frame OCR JSON under DIR/<battle-id>/turn_<N>/. "
        "Use to calibrate Mega Evolution / move keywords against real frames.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging.",
    )

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    video_path = Path(args.video)
    out_dir = Path(args.out)
    target_fps: float = args.target_fps
    dense_ocr_fps: float = args.ocr_dense_fps
    max_duration: int = args.max_duration_seconds

    if dense_ocr_fps < 1.0:
        log.error("--ocr-dense-fps must be at least 1.0.")
        return 1

    # Parse optional viewport override
    viewport_override: tuple[int, int, int, int] | None = None
    if args.viewport:
        try:
            vp_parts = [int(p.strip()) for p in args.viewport.split(",")]
            if len(vp_parts) != 4:
                raise ValueError("Expected exactly 4 comma-separated integers.")
            viewport_override = (vp_parts[0], vp_parts[1], vp_parts[2], vp_parts[3])
            log.info(
                "Anchor-driven crops in use; --viewport ignored except for fallback paths."
            )
        except ValueError as exc:
            log.error("Invalid --viewport %r: %s", args.viewport, exc)
            return 1

    try:
        from pokemon_recorder.pipeline import ingest
        from pokemon_recorder.pipeline.frame_classifier import classify
        from pokemon_recorder.pipeline.battle_detector import detect
        from pokemon_recorder.pipeline.ocr import OcrEngine
        from pokemon_recorder.pipeline.turn_extractor import (
            extract_team_rosters,
            extract_turns,
        )
        from pokemon_recorder.pipeline.viewport import find_game_viewport
        from pokemon_recorder.storage import repository
        from pokemon_recorder.domain.models import BattleRecord, deterministic_id

        # --- Duration guard (N7) ---
        video_source = ingest.probe(video_path)
        if video_source.duration_seconds > max_duration and not args.force:
            log.warning(
                "Video duration %.0fs exceeds --max-duration-seconds %d. "
                "Pass --force to process anyway.",
                video_source.duration_seconds,
                max_duration,
            )
            return 2

        log.info(
            "Processing %s (%.1f s, %.2f fps).",
            video_path,
            video_source.duration_seconds,
            video_source.fps,
        )

        # --- Compute viewport once from a probe frame (30 s in, or 10% of duration) ---
        probe_ts = min(30.0, video_source.duration_seconds * 0.1)
        cached_viewport: tuple[int, int, int, int] | None = None
        for _idx, _ts, probe_bgr in ingest.iter_window(video_path, probe_ts, probe_ts + 1.0):
            cached_viewport = find_game_viewport(probe_bgr, override=viewport_override)
            break
        if cached_viewport is None:
            # Fallback: build a dummy frame from known resolution to trigger heuristic
            h, w = video_source.resolution[1], video_source.resolution[0]
            dummy = np.zeros((h, w, 3), dtype=np.uint8)
            cached_viewport = find_game_viewport(dummy, override=viewport_override)
        vx, vy, vw, vh = cached_viewport
        log.info("Game viewport: x=%d y=%d w=%d h=%d", vx, vy, vw, vh)

        # Pass 1: stream frames, classify, collect lightweight metadata only
        # (no BGR arrays retained).  Memory is bounded to one frame at a time.
        end_cap: float | None = args.end_seconds
        if end_cap is not None:
            log.info("Pass 1 — classifying frames at %.1f fps (capped at %.1f s)...", target_fps, end_cap)
        else:
            log.info("Pass 1 — classifying frames at %.1f fps...", target_fps)
        # frame_meta: list of (frame_index, timestamp, frame_class, confidence)
        frame_meta: list[tuple[int, float, str, float]] = []
        for idx, ts, bgr in ingest.iter_frames(video_path, target_fps=target_fps):
            if end_cap is not None and ts > end_cap:
                break
            cls, conf = classify(bgr)
            frame_meta.append((idx, ts, cls, conf))
        log.info("Classified %d frames.", len(frame_meta))

        # Detect battle segments from lightweight classification stream.
        classifications = [(idx, cls, conf) for idx, _ts, cls, conf in frame_meta]
        segments = detect(classifications)
        log.info("Detected %d battle segment(s).", len(segments))

        if not segments:
            log.info("No battles detected — nothing to write.")
            return 0

        # Build index: frame_index → timestamp (for result-frame lookup)
        ts_by_index: dict[int, float] = {idx: ts for idx, ts, _cls, _conf in frame_meta}

        # Pass 2: per segment, re-decode only the needed frames.
        # OCR engine singleton shared across segments (single-threaded).
        ocr = OcrEngine()
        out_dir.mkdir(parents=True, exist_ok=True)

        video_basename = Path(video_source.path).name
        debug_crops_root: Path | None = (
            Path(args.debug_ocr_crops) if args.debug_ocr_crops else None
        )

        for i, segment in enumerate(segments):
            log.info(
                "Processing segment %d/%d (frames %d–%d)...",
                i + 1,
                len(segments),
                segment.start_frame,
                segment.end_frame,
            )

            segment_battle_id = deterministic_id(video_basename, segment.start_frame)
            segment_debug_dir: Path | None = (
                debug_crops_root / segment_battle_id if debug_crops_root else None
            )

            # Re-decode segment frames; keep only BATTLE_TURN for turn extraction
            # and all frames (including TEAM_PREVIEW) for roster extraction.
            seg_start_ts = ts_by_index.get(segment.start_frame, 0.0)
            seg_end_ts = ts_by_index.get(segment.end_frame, video_source.duration_seconds)
            # Include a small buffer around the segment for preview frames
            preview_start_ts = max(
                0.0,
                min(
                    (ts_by_index.get(f, seg_start_ts) for f in segment.team_preview_frames),
                    default=seg_start_ts,
                ) - 0.5,
            )

            # Build a set of BATTLE_TURN frame indices for fast lookup
            battle_turn_indices: set[int] = {
                idx for idx, _ts, cls, _conf in frame_meta
                if segment.start_frame <= idx <= segment.end_frame and cls == "BATTLE_TURN"
            }

            # Re-decode just the segment window at the same target_fps used in
            # Pass 1 — without this, iter_window defaults to None which decodes
            # every native frame (~30 fps × 1.2 MB/frame ≈ 11 GB/segment for a
            # 9k-frame segment, which is what blew memory to 50 GB across 7
            # segments before this fix).  Stream-filter to only retain frames
            # that Pass 1 classified as BATTLE_TURN; never materialize the full
            # segment list.
            result_frame_indices: set[int] = set(segment.result_frames or [])
            keep_indices = battle_turn_indices | result_frame_indices
            kept_frames: list[tuple[int, float, object]] = [
                (idx, ts, bgr)
                for idx, ts, bgr in ingest.iter_window(
                    video_path,
                    preview_start_ts,
                    seg_end_ts + 0.5,
                    target_fps=target_fps,
                )
                if idx in keep_indices
            ]
            battle_turn_frames = [f for f in kept_frames if f[0] in battle_turn_indices]
            segment_frames = kept_frames  # back-compat alias for the result-banner loop below

            # v0.3: roster extraction uses BATTLE_TURN hp_row crops instead of
            # TEAM_PREVIEW (team_preview_lineup anchor covers the whole viewport).
            rosters = extract_team_rosters(
                iter(battle_turn_frames),
                ocr,
                sample_every_n=5,
            )
            turns = extract_turns(
                segment,
                iter(battle_turn_frames),
                video_path,
                video_source.fps,
                ocr,
                dense_ocr_fps=dense_ocr_fps,
                debug_crops_dir=segment_debug_dir,
            )

            # Assign game_turn: MVP grouping — up to 4 actions per game turn
            # (VGC doubles: 2 Pokemon per side = up to 4 actions per game turn).
            # Real implementation would use banner-flash detection; this is an
            # index-division heuristic.
            for turn in turns:
                turn.game_turn = (turn.index // 4) + 1

            # Mark teams uncertain if selected_indices not populated (no TEAM_PREVIEW OCR yet)
            for team in rosters:
                if len(team.selected_indices) < 4:
                    # Use model_copy to set uncertain=True (Pydantic v2 immutability)
                    # Teams are not frozen; direct assignment is fine since extra="forbid"
                    # only blocks unknown fields, not mutation.
                    object.__setattr__(team, "uncertain", True)

            # Derive winner from BATTLE_RESULT frames via template-position match.
            # The WIN/LOSE result screen shows both outcomes side-by-side (WIN on
            # one half, LOSE on the other).  result_win.png is captured from the
            # player1 (我方) half — cv2.matchTemplate's peak position tells us
            # which half the WIN graphic appeared on:
            #   peak X < frame_w/2 → player1 won (matches capture position)
            #   peak X ≥ frame_w/2 → player2 won (WIN appeared on opponent side)
            # OCR is unreliable on the stylized art-text WIN/LOSE letters.
            import cv2 as _cv2
            from pokemon_recorder.pipeline.frame_classifier import _load_anchors as _la
            templates = _la()
            win_template = templates.get("result_win")

            winner = None
            if win_template is not None and segment.result_frames:
                result_frame_set = set(segment.result_frames)
                p1_votes = 0
                p2_votes = 0
                processed = 0
                for idx, _ts, bgr in segment_frames:
                    if idx not in result_frame_set:
                        continue
                    if processed >= 30:
                        break
                    processed += 1
                    gray = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2GRAY)
                    res = _cv2.matchTemplate(gray, win_template, _cv2.TM_CCOEFF_NORMED)
                    _, max_val, _, max_loc = _cv2.minMaxLoc(res)
                    if max_val < 0.6:
                        continue
                    half_w = bgr.shape[1] // 2
                    if max_loc[0] + win_template.shape[1] // 2 < half_w:
                        p1_votes += 1
                    else:
                        p2_votes += 1
                if p1_votes or p2_votes:
                    winner = "player1" if p1_votes > p2_votes else "player2"
                    log.info("Winner: %s (votes p1=%d p2=%d)", winner, p1_votes, p2_votes)

            battle_id = segment_battle_id

            all_weather = sorted({we for t in turns for we in t.weather_events})
            all_terrain = sorted({te for t in turns for te in t.terrain_events})
            all_mega = sorted({me for t in turns for me in t.mega_events})

            record = BattleRecord(
                id=battle_id,
                video=video_source,
                start_frame=segment.start_frame,
                end_frame=segment.end_frame,
                teams=rosters,
                turns=turns,
                winner=winner,
                all_weather_events=all_weather,
                all_terrain_events=all_terrain,
                all_mega_events=all_mega,
            )

            json_path, md_path = repository.save_battle(record, out_dir)
            log.info("Saved %s and %s.", json_path, md_path)

        log.info("Done — processed %d segment(s).", len(segments))
        return 0

    except Exception:
        log.exception("Unhandled exception in pipeline.")
        return 1


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(main())
