"""Download the reference Bilibili replay video.

Usage::

    python scripts/download_reference.py [BV_ID] [--out data/raw] [--cookies path]

Default BV_ID: BV12YowBoEnk

Use --cookies if HD quality requires login (pass a Netscape-format cookie file).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_DEFAULT_BV_ID = "BV12YowBoEnk"
_VIDEO_EXTENSIONS = (".mp4", ".mkv", ".flv", ".webm")


def _already_downloaded(out_dir: Path, bv_id: str) -> Path | None:
    """Return the existing file path if *bv_id* was already downloaded."""
    for ext in _VIDEO_EXTENSIONS:
        candidate = out_dir / f"{bv_id}{ext}"
        if candidate.is_file():
            return candidate
    return None


def download(bv_id: str, out_dir: Path, cookies_path: str | None = None) -> int:
    """Download *bv_id* from Bilibili into *out_dir*.

    Returns 0 on success, 1 on failure.
    """
    existing = _already_downloaded(out_dir, bv_id)
    if existing is not None:
        print(f"Already downloaded: {existing} — skipping.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    url = f"https://www.bilibili.com/video/{bv_id}/"

    ydl_opts: dict = {
        "format": "bv*+ba/b",
        "outtmpl": str(out_dir / f"{bv_id}.%(ext)s"),
        "merge_output_format": "mp4",
        "quiet": False,
    }
    if cookies_path:
        ydl_opts["cookiefile"] = cookies_path

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        return 0
    except DownloadError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download the reference Bilibili replay video via yt-dlp.",
    )
    parser.add_argument(
        "bv_id",
        nargs="?",
        default=_DEFAULT_BV_ID,
        metavar="BV_ID",
        help=f"Bilibili BV identifier (default: {_DEFAULT_BV_ID})",
    )
    parser.add_argument(
        "--out",
        default="data/raw",
        metavar="DIR",
        help="Output directory (default: data/raw)",
    )
    parser.add_argument(
        "--cookies",
        default=None,
        metavar="PATH",
        help="Path to Netscape-format cookie file. Use --cookies if HD quality requires login.",
    )

    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    return download(args.bv_id, out_dir, cookies_path=args.cookies)


if __name__ == "__main__":
    sys.exit(main())
