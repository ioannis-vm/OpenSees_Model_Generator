"""Expand a model-only building recipe JSON into an editable Studio model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from osmg.app.building import BuildingModelInput, building_model
from osmg.app.cli import JsonArgumentParser, _read_json
from osmg.app.cli_errors import EXIT_INPUT, CommandError
from osmg.app.model_document import canonical_model_json


def main() -> int:
    """Write canonical model JSON, never a solve request or result."""
    try:
        parser = JsonArgumentParser(description=__doc__)
        parser.add_argument(
            'recipe', type=Path, help='Recipe JSON file, or - for stdin.'
        )
        args = parser.parse_args()
        spec = BuildingModelInput.model_validate(_read_json(args.recipe))
        print(canonical_model_json(building_model(spec)))
    except CommandError as exc:
        print(
            json.dumps({'error': {'kind': exc.kind, 'message': str(exc)}}),
            file=sys.stderr,
        )
        return exc.status
    except ValueError as exc:
        print(
            json.dumps({'error': {'kind': 'invalid_recipe', 'message': str(exc)}}),
            file=sys.stderr,
        )
        return EXIT_INPUT
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
