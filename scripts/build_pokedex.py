"""Fetch all Pokemon species and moves from PokéAPI and write seed JSON files.

Output files:
  src/pokemon_recorder/domain/_data/pokemon_seed.json
  src/pokemon_recorder/domain/_data/moves_seed.json

Each file has the shape:
  {
    "_metadata": {"source": "...", "fetched_at": "...", "count": N},
    "entries": [
      {"id": 1, "english": "Bulbasaur", "canonical_zh": "妙蛙种子",
       "aliases": ["bulbasaur", "Bulbasaur", "妙蛙种子", ...]},
      ...
    ]
  }

Usage:
  python scripts/build_pokedex.py [--refresh] [--workers N]

  --refresh   Overwrite existing output files even if they are non-empty.
              Default: skip if files already exist and are non-empty.
  --workers N Number of parallel HTTP workers (default: 10).

The script is idempotent: re-running without --refresh is a no-op if the
output files are already present.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

_BASE = "https://pokeapi.co/api/v2/"
_REPO_ROOT = Path(__file__).parent.parent
_DATA_DIR = _REPO_ROOT / "src" / "pokemon_recorder" / "domain" / "_data"

# Languages to collect as aliases (PokéAPI returns all-lowercase language codes)
_ALIAS_LANGS = {"en", "ja", "ja-hrkt", "ja-roma", "zh-hans", "zh-hant", "ko", "de", "fr", "it", "es"}


def _fetch_json(url: str, retries: int = 2) -> dict:
    """Fetch JSON from *url* with simple retry logic."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError) as exc:
            if attempt < retries - 1:
                time.sleep(1.0)
            else:
                raise exc


def _build_entry(raw: dict) -> dict:
    """Convert a PokéAPI species/move record to a normalized seed entry."""
    entry_id = raw.get("id", 0)
    names: list[dict] = raw.get("names", [])

    english = ""
    canonical_zh = ""
    aliases: list[str] = []

    zh_hant_val = ""
    for name_obj in names:
        lang = name_obj.get("language", {}).get("name", "")
        val: str = name_obj.get("name", "").strip()
        if not val:
            continue
        if lang == "en":
            english = val
        if lang == "zh-hans":
            canonical_zh = val  # always prefer zh-hans (Simplified) — overwrite any earlier value
        if lang == "zh-hant" and not zh_hant_val:
            zh_hant_val = val  # save as fallback
        if lang in _ALIAS_LANGS:
            if val not in aliases:
                aliases.append(val)

    # zh-hans preferred; fall back to zh-hant; then English
    if not canonical_zh:
        canonical_zh = zh_hant_val or english

    # Also include the lowercase API slug as an alias
    slug: str = raw.get("name", "")
    if slug and slug not in aliases:
        aliases.append(slug)

    # Deduplicate aliases, preserving order
    seen: set[str] = set()
    unique_aliases: list[str] = []
    for a in aliases:
        if a not in seen:
            seen.add(a)
            unique_aliases.append(a)

    return {
        "id": entry_id,
        "english": english,
        "canonical_zh": canonical_zh,
        "aliases": unique_aliases,
    }


def _fetch_one(url: str) -> dict | None:
    """Fetch a single species or move URL and return a normalized entry, or None on failure."""
    try:
        raw = _fetch_json(url)
        return _build_entry(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"  SKIP {url}: {exc}", file=sys.stderr)
        return None


def _build_seed(list_url: str, workers: int, kind: str) -> tuple[list[dict], int]:
    """Fetch all entries for *list_url* and return (entries, skipped_count)."""
    print(f"Fetching {kind} list from {list_url} ...", flush=True)
    data = _fetch_json(list_url)
    results = data.get("results", [])
    total = len(results)
    print(f"  Found {total} {kind} entries. Fetching details with {workers} workers ...", flush=True)

    urls = [item["url"] for item in results]
    entries: list[dict | None] = [None] * total
    skipped = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_idx = {pool.submit(_fetch_one, url): i for i, url in enumerate(urls)}
        done = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            entry = future.result()
            entries[idx] = entry
            if entry is None:
                skipped += 1
            done += 1
            if done % 100 == 0 or done == total:
                print(f"  {done}/{total} {kind} fetched ({skipped} skipped)...", flush=True)

    good_entries = [e for e in entries if e is not None]
    # Sort by id for determinism
    good_entries.sort(key=lambda e: e["id"])
    return good_entries, skipped


def _write_seed(path: Path, entries: list[dict], source_url: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "_metadata": {
            "source": source_url,
            "fetched_at": datetime.now(tz=timezone.utc).isoformat(),
            "count": len(entries),
        },
        "entries": entries,
    }
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Wrote {path} ({len(entries)} entries)")


def _spot_check(pokemon_entries: list[dict]) -> None:
    """Verify 8 expected CN names from the reference video."""
    # Canonical zh-hans names from PokéAPI (may differ from old hardcoded seed).
    # 煤炭龟 / 炽焰咆哮虎 / 泥偶巨人 were incorrect in the old seed;
    # PokéAPI zh-hans: Coalossal=巨炭山, Skeledirge=骨纹巨声鳄, Stonjourner=巨石丁.
    expected = {
        "美纳斯": "Milotic",
        "班基拉斯": "Tyranitar",
        "沙奈朵": "Gardevoir",
        "一家鼠": "Maushold",
        "奇麒麟": "Farigiraf",
        "巨炭山": "Coalossal",
        "骨纹巨声鳄": "Skeledirge",
        "巨石丁": "Stonjourner",
    }
    cn_to_entry: dict[str, dict] = {}
    en_to_entry: dict[str, dict] = {}
    for e in pokemon_entries:
        cn_to_entry[e["canonical_zh"]] = e
        en_to_entry[e["english"].lower()] = e

    print("\nSpot-check (8 reference-video Pokemon):")
    all_ok = True
    for cn, en in expected.items():
        if cn in cn_to_entry:
            print(f"  OK  CN={cn!r:16}  EN={cn_to_entry[cn]['english']!r}")
        elif en.lower() in en_to_entry:
            entry = en_to_entry[en.lower()]
            print(f"  !!  CN={cn!r:16} NOT FOUND — EN={en!r} found as canonical_zh={entry['canonical_zh']!r}")
            all_ok = False
        else:
            print(f"  MISSING  CN={cn!r}  EN={en!r} — not found in PokéAPI data!")
            all_ok = False
    if all_ok:
        print("  All 8 spot-check entries verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PokéAPI seed JSON files.")
    parser.add_argument("--refresh", action="store_true", help="Re-fetch even if output files exist.")
    parser.add_argument("--workers", type=int, default=10, help="Parallel HTTP workers (default: 10).")
    args = parser.parse_args()

    pokemon_path = _DATA_DIR / "pokemon_seed.json"
    moves_path = _DATA_DIR / "moves_seed.json"

    # Check if already built
    if not args.refresh:
        if pokemon_path.exists() and pokemon_path.stat().st_size > 100:
            if moves_path.exists() and moves_path.stat().st_size > 100:
                print("Seed files already exist. Use --refresh to re-fetch.")
                return

    t0 = time.time()

    # Fetch Pokemon species
    pokemon_entries, pokemon_skipped = _build_seed(
        f"{_BASE}pokemon-species?limit=2000", args.workers, "pokemon-species"
    )

    # Fetch moves
    move_entries, move_skipped = _build_seed(
        f"{_BASE}move?limit=2000", args.workers, "moves"
    )

    elapsed = time.time() - t0

    # Write output
    _write_seed(pokemon_path, pokemon_entries, _BASE)
    _write_seed(moves_path, move_entries, _BASE)

    print(
        f"\nDone in {elapsed:.1f}s: "
        f"Wrote {len(pokemon_entries)} Pokemon (skipped {pokemon_skipped}), "
        f"{len(move_entries)} moves (skipped {move_skipped})."
    )

    # Spot check
    _spot_check(pokemon_entries)


if __name__ == "__main__":
    main()
