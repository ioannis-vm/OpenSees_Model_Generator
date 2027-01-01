"""Machine-readable signed linear static combinations of a canonical model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from osmg.analysis.combinations import combine_labeled_responses
from osmg.app.cli_errors import EXIT_INPUT, EXIT_SOLVER, CommandError
from osmg.app.model_document import model_sha256
from osmg.app.schemas import AnalyzeRequest, AnalyzeResponse, analyze_input_sha256

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable, Sequence


def _demand_vector(request: AnalyzeRequest, result: AnalyzeResponse) -> pd.Series:  # noqa: C901
    """Check complete expected named labels and native local action components.

    Raises:
        ValueError: Incompatible response or provenance.
    """
    provenance = result.provenance
    if (
        result.case_name != request.case_name  # noqa: PLR0916
        or result.unit_system != request.units
        or len(result.steps) != request.steps
        or provenance is None
        or provenance.input_sha256 != analyze_input_sha256(request)
        or provenance.completed_steps != request.steps
        or provenance.final_load_factor != 1.0
        or provenance.unit_system != request.units
    ):
        msg = f'Case {request.case_name!r} has incomplete or mismatched result provenance.'
        raise ValueError(msg)
    ndf = 3 if request.dimensionality == '2D Frame' else 6
    components = (
        ('Fx', 'Fy', 'Mz')
        if request.dimensionality == '2D Frame'
        else ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
    )
    nodes = {node.name for node in request.nodes}
    members = {beam.name for beam in request.beams}
    step = result.steps[-1]
    values: dict[tuple[str, str, str], float] = {}
    for response, mapping in (
        ('displacement', step.displacements),
        ('reaction', step.reactions),
    ):
        if set(mapping) != nodes or any(len(row) != ndf for row in mapping.values()):
            msg = f'Case {request.case_name!r} has incompatible {response} labels.'
            raise ValueError(msg)
        for name, row in mapping.items():
            for dof, value in enumerate(row, start=1):
                values[response, name, str(dof)] = value
    if set(step.member_forces) != members:
        msg = f'Case {request.case_name!r} has incompatible native member labels.'
        raise ValueError(msg)
    for name, action in step.member_forces.items():
        for end, mapping in (('i', action.i), ('j', action.j)):
            if set(mapping) != set(components):
                msg = f'Case {request.case_name!r} has incompatible native action labels.'
                raise ValueError(msg)
            for component, value in mapping.items():
                values['local_member_end_action', name, f'{end}:{component}'] = value
    return pd.Series(
        list(values.values()),
        index=pd.MultiIndex.from_tuples(
            values, names=['response', 'name', 'component']
        ),
        dtype=float,
    )


def combine_request(
    request: AnalyzeRequest,
    *,
    names: Sequence[str] | None = None,
    assume_linear_elastic: bool = False,
    solve_case: Callable[[AnalyzeRequest], AnalyzeResponse],
) -> dict[str, Any]:
    """Solve each named source once and return signed demands and governing combinations.

    Cases are independent linear elastic, small displacement loads with common
    stiffness, unit system, boundary conditions and reference configuration.
    Factors are specified by the user; no code checks or prescribed factors.
    An explicit zero factor still requires its named source to succeed.

    Raises:
        CommandError: Invalid selection, failed solve or incompatible demands.
        ValueError: Invalid canonical request.
    """
    if assume_linear_elastic is not True:
        raise CommandError(
            kind='linear_assumption_required',
            message='Use --assume-linear-elastic for independent linear static cases.',
            status=EXIT_INPUT,
        )
    if request.shells or request.bricks or request.dimensionality == '3D Solid':
        raise CommandError(
            kind='native_element_combination_unsupported',
            message='Response combinations currently support frame members only; no shell or brick demand combination is inferred.',
            status=EXIT_INPUT,
        )
    nonlinear_members = [
        beam.name for beam in request.beams if beam.transf_type != 'Linear'
    ]
    if nonlinear_members:
        raise CommandError(
            kind='nonlinear_transformation_unsupported',
            message=(
                'Linear static superposition requires Linear transformation for '
                f'every member; incompatible members: {", ".join(nonlinear_members)}.'
            ),
            status=EXIT_INPUT,
        )
    definitions = {item.name: item.factors for item in request.combinations}
    selected = list(definitions if names is None else names)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(definitions)
    ):
        raise CommandError(
            kind='invalid_combinations',
            message='Select unique existing named combinations; at least one is required.',
            status=EXIT_INPUT,
        )
    coefficients = {name: definitions[name] for name in selected}
    case_names = list(
        dict.fromkeys(case for terms in coefficients.values() for case in terms)
    )
    factors = (
        pd.DataFrame.from_dict(coefficients, orient='index')
        .reindex(columns=case_names)
        .fillna(0.0)
    )
    responses = {}
    provenance = {}
    reference = None
    for case in case_names:
        case_request = AnalyzeRequest.model_validate(
            {**request.model_dump(), 'case_name': case}
        )
        try:
            result = solve_case(case_request)
            responses[case] = _demand_vector(case_request, result)
            info = result.provenance
            if info is None:  # Explicit guard for static typing.
                msg = 'Missing case provenance.'
                raise ValueError(msg)  # noqa: TRY301
            basis = (
                result.model,
                info.topology_sha256,
                info.solver_version,
                info.analysis_settings,
            )
            if reference is not None and reference != basis:
                msg = f'Case {case!r} has incompatible analysis basis.'
                raise ValueError(msg)  # noqa: TRY301
            reference = basis
            provenance[case] = info.model_dump(mode='json')
        except (ValueError, RuntimeError) as exc:
            raise CommandError(
                kind='solve_failed',
                message=f'Case {case!r}: {exc}',
                status=EXIT_SOLVER,
            ) from exc
    try:
        table = combine_labeled_responses(factors, responses)
    except ValueError as exc:
        raise CommandError(
            kind='invalid_combination_results', message=str(exc), status=EXIT_SOLVER
        ) from exc
    identity = model_sha256(request)
    execution = {
        'model_sha256': identity,
        'analysis_type': 'linear_static_superposition',
        'assume_linear_elastic': True,
        'steps': request.steps,
        'combinations': selected,
        'factors': coefficients,
    }
    execution_hash = hashlib.sha256(
        json.dumps(
            execution, sort_keys=True, separators=(',', ':'), allow_nan=False
        ).encode('utf-8')
    ).hexdigest()
    return {
        'status': 'succeeded',
        'analysis_type': 'linear_static_superposition',
        'assume_linear_elastic': True,
        'unit_system': request.units,
        'model_sha256': identity,
        'execution_sha256': execution_hash,
        'steps_per_case': request.steps,
        'source_cases': provenance,
        'factors': factors.to_dict(orient='index'),
        'values': [
            {
                'combination': name,
                'response': response,
                'name': label,
                'component': component,
                'value': float(value),
            }
            for name, row in table.iterrows()
            for (response, label, component), value in row.items()
        ],
        'envelope': [
            {
                'response': response,
                'name': label,
                'component': component,
                'min': float(values.min()),
                'min_combination': values.idxmin(),
                'max': float(values.max()),
                'max_combination': values.idxmax(),
            }
            for (response, label, component), values in table.items()
        ],
    }


def combine_command(args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch a parsed combine CLI command using the isolated native worker.

    Raises:
        CommandError: Invalid command arguments or failed solve.
    """
    from fastapi import HTTPException  # noqa: PLC0415

    from osmg.app.api import _solve  # noqa: PLC0415
    from osmg.app.cli import publish_result, read_model_project  # noqa: PLC0415
    from osmg.app.cli_errors import EXIT_IO  # noqa: PLC0415

    def solve_case(request: AnalyzeRequest) -> AnalyzeResponse:
        try:
            return _solve(request)
        except HTTPException as exc:
            raise CommandError(
                kind='solve_failed',
                message=f'Case {request.case_name!r}: {exc.detail}',
                status=EXIT_SOLVER,
            ) from exc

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
                message='Refusing to replace input model.',
                status=EXIT_IO,
            )
        if not args.overwrite and (args.output.exists() or args.output.is_symlink()):
            raise CommandError(
                kind='output_exists',
                message='Output already exists; use a new file or --overwrite.',
                status=EXIT_IO,
            )
    model = read_model_project(args.project)
    # A saved GUI selection is not part of the canonical model. This command
    # defines its own transient execution controls independently of that selection.
    request = AnalyzeRequest.model_validate(
        {
            **model,
            'case_name': model['cases'][0]['name'],
            'steps': 1 if args.steps is None else args.steps,
        }
    )
    result = combine_request(
        request,
        names=args.combination,
        assume_linear_elastic=args.assume_linear_elastic,
        solve_case=solve_case,
    )
    if args.output is None:
        return result
    publish_result(args.output, result, overwrite=args.overwrite)
    return {
        'status': 'succeeded',
        'output': str(args.output),
        'model_sha256': result['model_sha256'],
        'execution_sha256': result['execution_sha256'],
        'combinations': list(result['factors']),
    }


def add_combine_command(commands: argparse._SubParsersAction) -> None:
    """Register CLI arguments; omit browser/HTTP requirements."""
    command = commands.add_parser(
        'combine', help='Solve named independent linear static combinations.'
    )
    command.add_argument(
        'project', type=Path, help='Canonical model file or - for stdin.'
    )
    command.add_argument(
        '--combination',
        action='append',
        help='Select a named combination (repeatable); default: all.',
    )
    command.add_argument(
        '--steps', type=int, help='Static load steps per source case (default: 1).'
    )
    command.add_argument(
        '--assume-linear-elastic',
        action='store_true',
        help='Affirm independent linear elastic small displacement cases.',
    )
    command.add_argument(
        '--output', type=Path, help='Atomically write JSON results.'
    )
    command.add_argument(
        '--overwrite',
        action='store_true',
        help='Explicitly replace an existing result file.',
    )
    command.set_defaults(handler=combine_command)
