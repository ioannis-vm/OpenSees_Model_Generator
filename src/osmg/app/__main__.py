"""Launch the optional workbench backend on the local loopback interface."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from osmg.app.api import create_app

MAX_PORT = 65535


def main() -> None:
    """Run the API server and optionally the production frontend."""
    parser = argparse.ArgumentParser(description='Launch the local OSMG workbench.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--ui-directory', type=Path)
    parser.add_argument(
        '--project-store',
        type=Path,
        help='Explicit local SQLite project revision store.',
    )
    args = parser.parse_args()
    if not 1 <= args.port <= MAX_PORT:
        parser.error('Port must be between 1 and 65535.')
    uvicorn.run(
        create_app(args.ui_directory, project_store=args.project_store),
        host='127.0.0.1',
        port=args.port,
    )


if __name__ == '__main__':
    main()
