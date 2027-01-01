"""Explicit bounded independent native case execution from a model snapshot."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from osmg.app.cli_errors import (
    EXIT_INPUT,
    EXIT_IO,
    EXIT_SOLVER,
    CommandError,
    CommandOutcome,
)
from osmg.app.model_document import canonical_model_document, model_sha256
from osmg.app.result_validation import verify_complete_result
from osmg.app.schemas import (
    MAX_CASES,
    MAX_MEMBER_STEPS,
    MAX_NODE_STEPS,
    MAX_POINT_VALUES,
    MAX_STEPS,
    AnalyzeRequest,
    AnalyzeResponse,
    analyze_input_sha256,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Sequence

# The native API worker semaphore allows two concurrent worker subprocesses.
MAX_JOBS = 2
# Bound the aggregate retained response data, in addition to native per-case
# limits. Larger campaigns can be split into separately identifiable batches.
MAX_BATCH_NODE_STEPS = MAX_JOBS * MAX_NODE_STEPS
MAX_BATCH_MEMBER_STEPS = MAX_JOBS * MAX_MEMBER_STEPS
MAX_BATCH_POINT_VALUES = MAX_JOBS * MAX_POINT_VALUES
BATCH_FORMAT = 'osmg-studio-case-batch'
BATCH_VERSION = 1


def _validate_batch_size(document: dict[str, Any], total_steps: int) -> None:
    if len(document['nodes']) * total_steps > MAX_BATCH_NODE_STEPS:
        msg = (
            f'Batch exceeds {MAX_BATCH_NODE_STEPS} node-steps; split the case list.'
        )
        raise ValueError(msg)
    element_count = sum(len(document[key]) for key in ('beams', 'shells', 'bricks'))
    if element_count * total_steps > MAX_BATCH_MEMBER_STEPS:
        msg = f'Batch exceeds {MAX_BATCH_MEMBER_STEPS} element-steps; split the case list.'
        raise ValueError(msg)
    point_values = 64 * len(document['shells']) + 96 * len(document['bricks'])
    if point_values * total_steps > MAX_BATCH_POINT_VALUES:
        msg = f'Batch exceeds {MAX_BATCH_POINT_VALUES} continuum point values; split the case list.'
        raise ValueError(msg)


def _requests(
    document: dict[str, Any],
    names: Sequence[str] | None,
    *,
    all_cases: bool,
    steps: int,
    jobs: int,
) -> list[AnalyzeRequest]:
    if type(jobs) is not int or not 1 <= jobs <= MAX_JOBS:
        msg = f'Choose between 1 and {MAX_JOBS} concurrent workers.'
        raise ValueError(msg)
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        msg = f'Choose between 1 and {MAX_STEPS} steps per case.'
        raise ValueError(msg)
    if all_cases and names:
        msg = 'Choose named cases or all cases, not both.'
        raise ValueError(msg)
    known = [case['name'] for case in document['cases']]
    selected = list(known) if all_cases else [name.strip() for name in (names or ())]
    if not selected:
        msg = 'Select at least one named case; no cases are implicitly selected.'
        raise ValueError(msg)
    if len(selected) > MAX_CASES or len(set(selected)) != len(selected):
        msg = 'Each selected case must occur exactly once within the batch limit.'
        raise ValueError(msg)
    for name in selected:
        if name not in known:
            msg = f'Unknown analysis case: {name!r}.'
            raise ValueError(msg)
    _validate_batch_size(document, len(selected) * steps)
    # Check every requested input before launching any solver. The complete
    # model (all patterns/cases/definitions) is shared by content, not by
    # OpenSees state; only the selected execution case changes.
    return [
        AnalyzeRequest.model_validate(
            {**document, 'case_name': name, 'steps': steps}
        )
        for name in selected
    ]


def _execute_case(
    request: AnalyzeRequest, solve_case: Callable[[AnalyzeRequest], AnalyzeResponse]
) -> dict[str, Any]:
    fingerprint = analyze_input_sha256(request)
    identity = {'case_name': request.case_name, 'input_sha256': fingerprint}
    try:
        result = solve_case(request)
        verify_complete_result(request, result)
    except CommandError as exc:
        return {
            **identity,
            'status': 'failed',
            'error': {'kind': exc.kind, 'message': str(exc)},
        }
    except (ValueError, RuntimeError, OSError) as exc:
        # A native failure or inconsistent result is independent of later
        # cases. No response data is attached to an incomplete result.
        return {
            **identity,
            'status': 'failed',
            'error': {'kind': 'solve_failed', 'message': str(exc)},
        }
    return {
        **identity,
        'status': 'succeeded',
        'run_id': result.provenance.run_id if result.provenance else None,
        'result': result.model_dump(mode='json'),
    }


def run_cases(
    model: dict[str, Any],
    *,
    solve_case: Callable[[AnalyzeRequest], AnalyzeResponse],
    names: Sequence[str] | None = None,
    all_cases: bool = False,
    steps: int = 1,
    jobs: int = 1,
) -> dict[str, Any]:
    """
    Run explicit independent cases from one canonical, model-only snapshot.

    Each request must use the isolated native worker. At most two worker
    calls run concurrently. Outputs preserve the requested case order.
    Individual solver failures are recorded and remaining cases proceed.

    Invalid selected requests or batch limits are rejected before solving.

    Returns:
        A versioned batch artifact with an explicit overall status and
        separately identified complete results and failed case errors.
    """
    document = canonical_model_document(model)
    requests = _requests(
        document, names, all_cases=all_cases, steps=steps, jobs=jobs
    )
    if jobs == 1:
        outcomes = [_execute_case(request, solve_case) for request in requests]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as executor:
            futures = [
                executor.submit(_execute_case, request, solve_case)
                for request in requests
            ]
            outcomes = [future.result() for future in futures]
    succeeded = sum(outcome['status'] == 'succeeded' for outcome in outcomes)
    failed = len(outcomes) - succeeded
    status = 'succeeded' if not failed else 'partial' if succeeded else 'failed'
    return {
        'format': BATCH_FORMAT,
        'version': BATCH_VERSION,
        'status': status,
        'model_sha256': model_sha256(document),
        'unit_system': document['units'],
        'requested': {
            'cases': [request.case_name for request in requests],
            'steps': steps,
            'jobs': jobs,
        },
        'succeeded_count': succeeded,
        'failed_count': failed,
        'cases': outcomes,
    }


def run_cases_command(args: argparse.Namespace) -> CommandOutcome:
    """
    Execute a batch without a GUI or server and optionally publish a result file.

    Raises:
        CommandError: Invalid output path, case selection or input.
        ValidationError: Native request validation fails.
    """
    from osmg.app.cli import publish_result, read_model_project  # noqa: PLC0415

    if args.overwrite and args.output is None:
        raise CommandError(
            kind='usage_error',
            message='--overwrite requires --output.',
            status=EXIT_INPUT,
        )
    if args.output is not None:
        if (
            args.project != Path('-')
            and args.output.resolve() == args.project.resolve()
        ):
            raise CommandError(
                kind='output_is_input',
                message='Refusing to replace the input project.',
                status=EXIT_IO,
            )
        if not args.overwrite and (args.output.exists() or args.output.is_symlink()):
            raise CommandError(
                kind='output_exists',
                message='Output already exists; choose a new file or use --overwrite.',
                status=EXIT_IO,
            )

    def solve_case(request: AnalyzeRequest) -> AnalyzeResponse:
        # Import the API/graphics dependencies only after the entire batch
        # and output destination pass preflight validation.
        from fastapi import HTTPException  # noqa: PLC0415

        from osmg.app.api import _solve  # noqa: PLC0415

        try:
            return _solve(request)
        except HTTPException as exc:
            raise CommandError(
                kind='solve_failed', message=str(exc.detail), status=EXIT_SOLVER
            ) from exc

    document = read_model_project(args.project)
    try:
        batch = run_cases(
            document,
            solve_case=solve_case,
            names=args.case,
            all_cases=args.all,
            steps=args.steps,
            jobs=args.jobs,
        )
    except ValidationError:
        # Let the shared CLI render sanitized, machine-readable field errors.
        raise
    except ValueError as exc:
        raise CommandError(
            kind='invalid_project', message=str(exc), status=EXIT_INPUT
        ) from exc

    status = 0 if batch['status'] == 'succeeded' else EXIT_SOLVER
    if args.output is None:
        return CommandOutcome(payload=batch, exit_status=status)
    # For an explicitly requested batch artifact, preserve successful cases
    # and failure diagnostics in the same atomic document, even on exit 4.
    publish_result(args.output, batch, overwrite=args.overwrite)
    summary = {
        **batch,
        'output': str(args.output),
        'cases': [
            {key: value for key, value in case.items() if key != 'result'}
            for case in batch['cases']
        ],
    }
    return CommandOutcome(payload=summary, exit_status=status)


def add_run_cases_command(commands: argparse._SubParsersAction) -> None:
    """Register the explicit case-selection batch command."""
    command = commands.add_parser(
        'run-cases', help='Run explicitly selected independent native static cases.'
    )
    command.add_argument('project', type=Path, help='Model file or - for stdin.')
    selection = command.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        '--case', action='append', help='Select a named case (repeatable).'
    )
    selection.add_argument(
        '--all', action='store_true', help='Explicitly select every case.'
    )
    command.add_argument(
        '--steps', type=int, default=1, help='Load steps per case (default 1).'
    )
    command.add_argument(
        '--jobs',
        type=int,
        choices=range(1, MAX_JOBS + 1),
        default=1,
        help='Concurrent isolated native workers (default 1).',
    )
    command.add_argument(
        '--output', type=Path, help='Atomically write the batch JSON.'
    )
    command.add_argument(
        '--overwrite',
        action='store_true',
        help='Explicitly replace an existing batch file.',
    )
    command.set_defaults(handler=run_cases_command)
