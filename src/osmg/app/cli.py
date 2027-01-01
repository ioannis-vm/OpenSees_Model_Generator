"""Headless OSMG Studio commands for engineers, scripts and parallel agents."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from osmg.app.cli_errors import (
    EXIT_INPUT,
    EXIT_INTERNAL,
    EXIT_IO,
    EXIT_SOLVER,
    CommandError,
    CommandOutcome,
)
from osmg.app.model_document import canonical_model_document, model_sha256
from osmg.app.result_validation import verify_complete_result
from osmg.app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ModelInput,
    analyze_input_sha256,
)

PROJECT_FORMAT = 'osmg-studio'
PROJECT_VERSION = 1
LEGACY_STEPS = 4
MAX_INPUT_BYTES = 2 * 1024 * 1024


class JsonArgumentParser(argparse.ArgumentParser):
    """Keep invocation errors machine-readable, even before a command runs."""

    def error(self, message: str) -> None:  # noqa: PLR6301
        """
        Report invalid command-line arguments.

        Raises:
            CommandError: Arguments are invalid.
        """
        raise CommandError(kind='usage_error', message=message, status=EXIT_INPUT)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in pairs:
        if key in output:
            msg = f'Duplicate JSON key: {key!r}.'
            raise ValueError(msg)
        output[key] = value
    return output


def _reject_nonfinite(token: str) -> None:
    msg = f'Nonfinite JSON number: {token}.'
    raise ValueError(msg)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        if path == Path('-'):
            content = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
        else:
            with path.open('rb') as stream:
                content = stream.read(MAX_INPUT_BYTES + 1)
    except OSError as exc:
        raise CommandError(
            kind='input_io_error', message=str(exc), status=EXIT_IO
        ) from exc
    if len(content) > MAX_INPUT_BYTES:
        raise CommandError(
            kind='invalid_project',
            message='Model JSON exceeds the 2 MiB input limit.',
            status=EXIT_INPUT,
        )
    try:
        data = json.loads(
            content,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonfinite,
        )
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise CommandError(
            kind='invalid_json', message=str(exc), status=EXIT_INPUT
        ) from exc
    if not isinstance(data, dict):
        raise CommandError(
            kind='invalid_project',
            message='Model JSON must contain an object.',
            status=EXIT_INPUT,
        )
    return data


def _versioned_parts(data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Check the versioned wrapper without validating execution selections.

    Raises:
        CommandError: The versioned document structure is invalid.
    """
    if set(data) != {'format', 'version', 'project', 'analysis'}:
        raise CommandError(
            kind='invalid_project',
            message='A versioned Studio document requires only format, version, project and analysis.',
            status=EXIT_INPUT,
        )
    if data['format'] != PROJECT_FORMAT:
        raise CommandError(
            kind='invalid_project',
            message='Unknown Studio project format.',
            status=EXIT_INPUT,
        )
    if type(data['version']) is not int or data['version'] != PROJECT_VERSION:
        raise CommandError(
            kind='invalid_project',
            message='Unsupported Studio project version.',
            status=EXIT_INPUT,
        )
    project = data['project']
    analysis = data['analysis']
    if not isinstance(project, dict) or {'case_name', 'steps'} & project.keys():
        raise CommandError(
            kind='invalid_project',
            message='The document project must contain only model data.',
            status=EXIT_INPUT,
        )
    if not isinstance(analysis, dict) or set(analysis) != {'caseName', 'steps'}:
        raise CommandError(
            kind='invalid_project',
            message='The document analysis requires caseName and steps.',
            status=EXIT_INPUT,
        )
    return project, analysis


def normalize_project(data: dict[str, Any]) -> AnalyzeRequest:
    """
    Migrate the accepted project forms to the single native request schema.

    Native model validation is delegated to AnalyzeRequest.

    Returns:
        A validated solve-ready request.

    Raises:
        CommandError: Invalid format, version, or wrapper structure.
    """
    if 'format' in data or 'version' in data:
        project, analysis = _versioned_parts(data)
        data = {
            **project,
            'case_name': analysis['caseName'],
            'steps': analysis['steps'],
        }
    elif 'case_name' not in data and 'steps' not in data:
        # The exact same migration as Studio's legacy bare model loader.
        cases = data.get('cases')
        first = cases[0] if isinstance(cases, list) and cases else None
        if not isinstance(first, dict) or 'name' not in first:
            raise CommandError(
                kind='invalid_project',
                message='A legacy project requires a named load case.',
                status=EXIT_INPUT,
            )
        data = {**data, 'case_name': first['name'], 'steps': LEGACY_STEPS}
    return AnalyzeRequest.model_validate(data)


def read_model_project(path: Path) -> dict[str, Any]:
    """
    Read a canonical model-only document for revision or model comparison.

    Saved execution selection (including a stale case or step count) is not
    part of the model. Wrapper structure and all model definitions are
    nevertheless validated, and unknown model properties are rejected.
    """
    data = _read_json(path)
    if 'format' in data or 'version' in data:
        data, _ = _versioned_parts(data)
    return canonical_model_document(data)


def read_project(path: Path) -> AnalyzeRequest:
    """Read and validate a Studio document, direct request, or legacy project."""
    return normalize_project(_read_json(path))


def _request(args: argparse.Namespace) -> AnalyzeRequest:
    request = read_project(args.project)
    # Never mask invalid source data with a command-line override.
    override = request.model_dump()
    if args.case is not None:
        override['case_name'] = args.case
    if args.steps is not None:
        override['steps'] = args.steps
    return AnalyzeRequest.model_validate(override)


def accepted_input_schema() -> dict[str, Any]:
    """
    Describe supported input forms from the native request schema.

    JSON Schema describes data shape. The engine additionally checks reference
    integrity, duplicate names, model dimensions, and analysis limits.
    """
    direct = AnalyzeRequest.model_json_schema()
    definitions = direct.pop('$defs', {})
    legacy = deepcopy(direct)
    legacy['title'] = 'Legacy unwrapped Studio project'
    for key in ('case_name', 'steps'):
        legacy['properties'].pop(key, None)
        if key in legacy['required']:
            legacy['required'].remove(key)
    wrapper = {
        'title': 'Versioned Studio project',
        'type': 'object',
        'additionalProperties': False,
        'required': ['format', 'version', 'project', 'analysis'],
        'properties': {
            'format': {'type': 'string', 'const': PROJECT_FORMAT},
            'version': {'type': 'integer', 'const': PROJECT_VERSION},
            'project': legacy,
            'analysis': {
                'type': 'object',
                'additionalProperties': False,
                'required': ['caseName', 'steps'],
                'properties': {
                    'caseName': deepcopy(direct['properties']['case_name']),
                    'steps': deepcopy(direct['properties']['steps']),
                },
            },
        },
    }
    return {
        '$schema': 'https://json-schema.org/draft/2020-12/schema',
        '$defs': definitions,
        'title': 'OSMG Studio CLI input',
        'description': (
            'Versioned Studio project, direct AnalyzeRequest or legacy bare project. '
            'Native cross-reference and analysis size validation also applies.'
        ),
        'oneOf': [wrapper, direct, legacy],
    }


def publish_result(
    path: Path, payload: dict[str, Any], *, overwrite: bool = False
) -> None:
    """
    Publish a whole JSON result without exposing partial or overwritten data.

    Raises:
        CommandError: Result path exists or writing fails.
    """
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            encoding='utf-8',
            prefix='.osmg-result-',
            suffix='.tmp',
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            temporary.replace(path)
        else:
            # Hard-link publication is atomic AND refuses existing targets,
            # including simultaneous writes by another agent. Unlike a
            # preflight existence check, this has no time-of-check race.
            os.link(temporary, path)
    except FileExistsError as exc:
        raise CommandError(
            kind='output_exists',
            message='Output already exists; choose a new file or use --overwrite.',
            status=EXIT_IO,
        ) from exc
    except OSError as exc:
        raise CommandError(
            kind='output_io_error', message=str(exc), status=EXIT_IO
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _schema(args: argparse.Namespace) -> dict[str, Any]:
    if args.kind == 'model':
        return ModelInput.model_json_schema()
    if args.kind == 'request':
        return AnalyzeRequest.model_json_schema()
    if args.kind == 'result':
        return AnalyzeResponse.model_json_schema()
    return accepted_input_schema()


def _validated_model(args: argparse.Namespace) -> dict[str, Any]:
    """Validate and identify model definitions, including incomplete drafts."""
    document = read_model_project(args.project)
    collections = (
        'nodes',
        'sections',
        'beams',
        'supports',
        'load_patterns',
        'cases',
        'combinations',
        'mass_sources',
        'modal_cases',
        'response_spectrum_cases',
        'sequence_cases',
        'reference_grids',
        'shell_sections',
        'shells',
        'solid_materials',
        'bricks',
    )
    counts = {kind: len(document[kind]) for kind in collections}
    # Count stored assignment records once, independent of which cases use
    # a pattern or what factors/steps would apply during an execution.
    for response, key in (
        ('nodal_loads', 'loads'),
        ('member_loads', 'member_loads'),
    ):
        inline_count = sum(len(case[key]) for case in document['cases'])
        pattern_count = sum(
            len(pattern[key]) for pattern in document['load_patterns']
        )
        counts[f'inline_case_{response}'] = inline_count
        counts[f'pattern_{response}'] = pattern_count
        counts[response] = inline_count + pattern_count
    counts['sequence_stages'] = sum(
        len(sequence['stages']) for sequence in document['sequence_cases']
    )
    counts['nodal_mass_assignments'] = sum(
        len(source['masses']) for source in document['mass_sources']
    )
    return {
        'status': 'model_valid',
        'validation_scope': 'model_definitions',
        'model_sha256': model_sha256(document),
        'name': document['name'],
        'dimensionality': document['dimensionality'],
        'unit_system': document['units'],
        'counts': counts,
    }


def _validated(args: argparse.Namespace) -> dict[str, Any]:
    request = _request(args)
    return {
        'status': 'valid',
        'model_sha256': model_sha256(request),
        'input_sha256': analyze_input_sha256(request),
        'unit_system': request.units,
        'case_name': request.case_name,
        'steps': request.steps,
        'cases': [case.name for case in request.cases],
    }


def _solve_command(args: argparse.Namespace) -> dict[str, Any]:
    request = _request(args)
    output = args.output
    if output is None and args.overwrite:
        msg = '--overwrite requires --output.'
        raise CommandError(kind='usage_error', message=msg, status=EXIT_INPUT)
    if output is not None:
        if args.project != Path('-') and output.resolve() == args.project.resolve():
            raise CommandError(
                kind='output_is_input',
                message='Refusing to replace the input project.',
                status=EXIT_IO,
            )
        if not args.overwrite and (output.exists() or output.is_symlink()):
            raise CommandError(
                kind='output_exists',
                message='Output already exists; choose a new file or use --overwrite.',
                status=EXIT_IO,
            )
    # Only load backend dependencies after input/output preflight. The native
    # worker still runs in isolation; no server, browser or Node is required.
    from fastapi import HTTPException  # noqa: PLC0415

    from osmg.app.api import _solve  # noqa: PLC0415

    try:
        result = _solve(request)
    except HTTPException as exc:
        raise CommandError(
            kind='solve_failed', message=str(exc.detail), status=EXIT_SOLVER
        ) from exc

    try:
        verify_complete_result(request, result)
    except ValueError as exc:
        raise CommandError(
            kind='solve_failed', message=str(exc), status=EXIT_SOLVER
        ) from exc
    data = result.model_dump(mode='json')
    if output is None:
        return data
    publish_result(output, data, overwrite=args.overwrite)
    return {
        'status': 'succeeded',
        'output': str(output),
        'model_sha256': model_sha256(request),
        'input_sha256': analyze_input_sha256(request),
        'case_name': result.case_name,
        'unit_system': result.unit_system,
        'recorded_steps': len(result.steps),
    }


def _parser() -> argparse.ArgumentParser:
    from osmg.app.case_batch_cli import add_run_cases_command  # noqa: PLC0415
    from osmg.app.combination_cli import add_combine_command  # noqa: PLC0415

    parser = JsonArgumentParser(
        prog='osmg-studio',
        description='Validate and solve OSMG Studio JSON models without a browser.',
    )
    commands = parser.add_subparsers(dest='command', required=True)
    schema = commands.add_parser('schema', help='Print native JSON Schema.')
    schema.add_argument(
        '--kind',
        choices=('input', 'model', 'request', 'result'),
        default='input',
        help='Accepted run input forms (default), bare model definition, native request, or native result.',
    )
    model = commands.add_parser(
        'validate-model',
        help='Validate model definitions (including drafts), without checking run readiness.',
    )
    model.add_argument('project', type=Path, help='Project file, or - for stdin.')
    for name in ('validate', 'solve'):
        command = commands.add_parser(
            name, help=f'{name.capitalize()} a Studio model.'
        )
        command.add_argument(
            'project', type=Path, help='Project file, or - for stdin.'
        )
        command.add_argument('--case', help='Override the named static load case.')
        command.add_argument(
            '--steps', type=int, help='Override the number of static load steps.'
        )
        if name == 'solve':
            command.add_argument(
                '--output',
                type=Path,
                help='Write result JSON atomically to this path.',
            )
            command.add_argument(
                '--overwrite',
                action='store_true',
                help='Explicitly replace an existing result file.',
            )
    add_combine_command(commands)
    add_run_cases_command(commands)
    return parser


def main() -> int:
    """Dispatch headless commands; stdout is JSON and failures are JSON stderr."""
    try:
        args = _parser().parse_args()
        action = getattr(args, 'handler', None)
        if action is None:
            action = {
                'schema': _schema,
                'validate-model': _validated_model,
                'validate': _validated,
                'solve': _solve_command,
            }[args.command]
        result = action(args)
        if isinstance(result, CommandOutcome):
            print(
                json.dumps(
                    result.payload, ensure_ascii=False, allow_nan=False, indent=2
                )
            )
            return result.exit_status
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    except ValidationError as exc:
        details = [
            {key: item[key] for key in ('loc', 'type', 'msg')}
            for item in exc.errors()
        ]
        return _report(
            CommandError(
                kind='invalid_project',
                message='Model validation failed.',
                status=EXIT_INPUT,
                details=details,
            )
        )
    except CommandError as exc:
        return _report(exc)
    except ImportError as exc:
        return _report(
            CommandError(
                kind='dependency_missing',
                message=f'Install the OSMG app dependencies (pip install osmg[app]): {exc!s}',
                status=EXIT_INTERNAL,
            )
        )
    except (OSError, RuntimeError) as exc:
        return _report(
            CommandError(
                kind='internal_error', message=str(exc), status=EXIT_INTERNAL
            )
        )
    return 0


def _report(error: CommandError) -> int:
    detail: dict[str, Any] = {'kind': error.kind, 'message': str(error)}
    if error.details is not None:
        detail['details'] = error.details
    print(json.dumps({'error': detail}, ensure_ascii=False), file=sys.stderr)
    return error.status


if __name__ == '__main__':
    raise SystemExit(main())
