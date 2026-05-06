"""Dashboard server for browsing battle reports.

Run with::

    python -m pokemon_recorder.server [--reports DIR] [--host HOST] [--port PORT]

The dashboard serves a minimal HTML/JS UI plus a JSON API over the reports
written by the main pipeline (default ``data/reports``).
"""

from pokemon_recorder.server.app import create_app

__all__ = ["create_app"]
