"""``python -m pokemon_recorder.server`` — launches the dashboard with uvicorn."""

from __future__ import annotations

import argparse

import uvicorn

from pokemon_recorder.server.app import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokemon_recorder.server")
    parser.add_argument("--reports", default="data/reports", metavar="DIR")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", default=False)
    args = parser.parse_args(argv)

    app = create_app(reports_dir=args.reports)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
