"""Isolated native modal analysis and explicit user-defined SRSS spectrum demands."""

from __future__ import annotations

import hashlib
import json
import subprocess  # noqa: S404
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from pydantic import Field, ValidationError

from osmg.app.cli import JsonArgumentParser, _report, read_model_project
from osmg.app.cli_errors import EXIT_INPUT, EXIT_SOLVER, CommandError
from osmg.app.model_document import model_sha256
from osmg.app.schemas import MAX_NODE_STEPS, JsonModel, ModelInput, Name
from osmg.core.common import NDF, NDM

if TYPE_CHECKING:
    from osmg.app.schemas import ModalCaseInput, ResponseSpectrumCaseInput

_TIMEOUT_SECONDS = 90
_WORKER_ARG_COUNT = 4
_MAX_RELATIVE = 100


class RelativeRequest(JsonModel):
    """One node-pair difference formed within each mode before SRSS."""

    node_i: Name
    node_j: Name
    dof: int = Field(ge=1, le=6)


class ModalRunRequest(JsonModel):
    """One execution selection, separate from the model-only revision."""

    model: ModelInput
    kind: Literal['modal', 'spectrum']
    case_name: Name
    relative: list[RelativeRequest] = Field(
        default_factory=list, max_length=_MAX_RELATIVE
    )


def _select(  # noqa: C901
    source: ModalRunRequest,
) -> tuple[ModalCaseInput, ResponseSpectrumCaseInput | None]:
    model = source.model
    if model.shells or model.bricks or model.dimensionality == '3D Solid':
        msg = 'Modal and response spectrum execution currently supports frame members only; native shells and bricks are static-only.'
        raise ValueError(msg)
    spectrum = None
    modal_name = source.case_name
    if source.kind == 'spectrum':
        spectrum = next(
            (
                case
                for case in model.response_spectrum_cases
                if case.name == source.case_name
            ),
            None,
        )
        if spectrum is None:
            msg = 'Unknown response spectrum case.'
            raise ValueError(msg)
        modal_name = spectrum.modal_case
    modal = next(
        (case for case in model.modal_cases if case.name == modal_name), None
    )
    if modal is None:
        msg = 'Unknown modal case.'
        raise ValueError(msg)
    if (
        not model.beams
        or not model.nodes
        or not any(any(support.dofs) for support in model.supports)
    ):
        msg = 'Modal analysis requires connected beam geometry and restraints.'
        raise ValueError(msg)
    if any(beam.transf_type != 'Linear' for beam in model.beams):
        msg = 'Modal and response spectrum analyses require Linear transformations on all beams.'
        raise ValueError(msg)
    if len(model.nodes) * modal.num_modes > MAX_NODE_STEPS:
        msg = 'Number of nodes times modes exceeds the modal result limit.'
        raise ValueError(msg)
    if source.relative and spectrum is None:
        msg = 'Relative displacement demands require a response spectrum case.'
        raise ValueError(msg)
    node_names = {node.name for node in model.nodes}
    for pair in source.relative:
        if pair.node_i not in node_names or pair.node_j not in node_names:
            msg = 'Relative displacement request references an unknown node.'
            raise ValueError(msg)
        if pair.dof > NDF[model.dimensionality]:
            msg = 'Relative displacement DOF is outside the model dimensionality.'
            raise ValueError(msg)
    return modal, spectrum


def _active_masses(
    source: ModalRunRequest, modal: ModalCaseInput
) -> dict[str, list[float]]:
    model = source.model
    mass_source = next(
        item for item in model.mass_sources if item.name == modal.mass_source
    )
    fixed = {support.node: support.dofs for support in model.supports}
    active = {}
    for mass in mass_source.masses:
        restraints = fixed.get(mass.node, [False] * NDF[model.dimensionality])
        # Explicitly avoid fixed-DOF masses appearing in a participation denominator.
        if any(
            value > 0.0 and restrained
            for value, restrained in zip(mass.values, restraints, strict=True)
        ):
            msg = 'Nonzero masses on restrained DOFs are unsupported; assign mass to free DOFs.'
            raise ValueError(msg)
        active[mass.node] = mass.values  # noqa: PD011
    if (
        sum(value > 0 for values in active.values() for value in values)
        < modal.num_modes
    ):
        msg = 'Requested modes exceed the number of positive free diagonal mass entries.'
        raise ValueError(msg)
    return active


def _named_vector(
    values: pd.Series, nodes: dict[str, Any], ndf: int
) -> dict[str, list[float]]:
    return {
        name: [float(values.loc[node.uid, dof]) for dof in range(1, ndf + 1)]
        for name, node in nodes.items()
    }


def _modal_properties(
    eigenvectors: pd.DataFrame, masses: np.ndarray, ndm: int
) -> list[dict[str, Any]]:
    phi = eigenvectors.to_numpy(dtype=float)
    generalized_mass = (phi**2) @ masses
    if not np.isfinite(generalized_mass).all() or (generalized_mass <= 0.0).any():
        msg = 'Native eigenvectors must have positive finite generalized mass.'
        raise ValueError(msg)
    dofs = eigenvectors.columns.get_level_values('dof')
    records: list[dict[str, Any]] = [
        {'generalized_mass': float(mass), 'directions': {}}
        for mass in generalized_mass
    ]
    for dof in range(1, ndm + 1):
        influence_mass = masses * (dofs == dof)
        total = float(influence_mass.sum())
        excitation = phi @ influence_mass
        gamma = excitation / generalized_mass
        effective = excitation**2 / generalized_mass
        for i, record in enumerate(records):
            record['directions'][str(dof)] = {
                'participation_factor': float(gamma[i]),
                'effective_mass': float(effective[i]),
                'effective_mass_fraction': float(effective[i] / total)
                if total
                else None,
                'total_directional_mass': total,
            }
    return records


def _execute_native(source: ModalRunRequest, directory: Path) -> dict[str, Any]:
    # Imported only inside the isolated execution process.
    from osmg.analysis.common import PointMass  # noqa: PLC0415
    from osmg.analysis.response_spectrum import (  # noqa: PLC0415
        response_spectrum_from_modal_analysis,
    )
    from osmg.analysis.solver import (  # noqa: PLC0415
        ModalAnalysis,
        ModalAnalysisSettings,
        ops,
    )
    from osmg.app.worker import _build  # noqa: PLC0415

    modal, spectrum = _select(source)
    masses = _active_masses(source, modal)
    model = source.model
    builder = _build(model)
    load_case = builder.load_cases.modal[modal.name]
    from osmg.analysis.supports import FixedSupport  # noqa: PLC0415

    for support in model.supports:
        load_case.fixed_supports[builder.nodes[support.node].uid] = FixedSupport(
            tuple(support.dofs)
        )
    for node, values in masses.items():
        load_case.mass_registry[builder.nodes[node].uid] = PointMass(values)
    analysis = ModalAnalysis(
        model=builder.model,
        load_case=load_case,
        settings=ModalAnalysisSettings(
            num_modes=modal.num_modes,
            retrieve_basic_forces=False,
            result_directory=str(directory),
        ),
    )
    started = datetime.now(UTC).isoformat()
    try:
        analysis.run_modal()
        eigenvectors = analysis.recorders['default_node'].get_data()
        periods = np.asarray(analysis.periods, dtype=float)
        ndf, ndm = NDF[model.dimensionality], NDM[model.dimensionality]
        expected_columns = {
            (node.uid, dof)
            for node in builder.nodes.values()
            for dof in range(1, ndf + 1)
        }
        if (
            list(eigenvectors.index) != list(range(1, modal.num_modes + 1))
            or set(eigenvectors.columns) != expected_columns
            or not eigenvectors.columns.is_unique
            or len(periods) != modal.num_modes
        ):
            msg = 'Native modal results are incomplete or invalid.'
            raise ValueError(msg)
        if (
            not np.isfinite(eigenvectors.to_numpy(dtype=float)).all()
            or not np.isfinite(periods).all()
            or (periods <= 0).any()
        ):
            msg = 'Native modal results are incomplete or invalid.'
            raise ValueError(msg)
        mass_registry = load_case.mass_registry
        mass_vector = np.asarray(
            [
                mass_registry[node][dof - 1] if node in mass_registry else 0.0
                for node, dof in eigenvectors.columns
            ]
        )
        properties = _modal_properties(eigenvectors, mass_vector, ndm)
        result = {
            'kind': source.kind,
            'case_name': source.case_name,
            'modal_case': modal.name,
            'mass_source': modal.mass_source,
            'unit_system': model.units,
            'model_sha256': model_sha256(model),
            'input_sha256': hashlib.sha256(
                json.dumps(
                    source.model_dump(mode='json'),
                    sort_keys=True,
                    separators=(',', ':'),
                    allow_nan=False,
                ).encode('utf-8')
            ).hexdigest(),
            'run_id': uuid4().hex,
            'solver_version': str(ops.version()),
            'started_utc': started,
            'modes': [
                {
                    'mode': mode,
                    'period': float(periods[mode - 1]),
                    'eigenvector': _named_vector(
                        eigenvectors.loc[mode], builder.nodes, ndf
                    ),
                    **properties[mode - 1],
                }
                for mode in range(1, modal.num_modes + 1)
            ],
            'assumptions': 'Unstressed linear elastic model; explicit diagonal nodal masses only. Native mode shape normalization/sign is arbitrary.',
        }
        if spectrum is not None:
            rsa = response_spectrum_from_modal_analysis(
                analysis,
                pd.Series(spectrum.accelerations, index=spectrum.periods),
                excitation_dof=spectrum.excitation_dof,
            )
            result['spectrum'] = {
                'method': 'SRSS',
                'excitation_dof': spectrum.excitation_dof,
                'modal_properties': [
                    {'mode': int(mode), **row.to_dict()}
                    for mode, row in rsa.modal_properties.iterrows()
                ],
                'modal_displacements': [
                    {
                        'mode': int(mode),
                        'nodes': _named_vector(row, builder.nodes, ndf),
                    }
                    for mode, row in rsa.modal_displacements.iterrows()
                ],
                'srss_displacements': _named_vector(
                    rsa.srss_displacements(), builder.nodes, ndf
                ),
                'srss_relative_displacements': [
                    {
                        **pair.model_dump(),
                        'value': rsa.srss_relative_displacement(
                            builder.nodes[pair.node_i].uid,
                            builder.nodes[pair.node_j].uid,
                            pair.dof,
                        ),
                    }
                    for pair in source.relative
                ],
                'limitations': 'Unsigned SRSS peak estimates, not a simultaneous deformed state. Closely spaced modes may require CQC; no CQC, missing-mass correction, member force recovery or code-specific adequacy checks.',
            }
        result['finished_utc'] = datetime.now(UTC).isoformat()
        return result
    finally:
        ops.wipe()


def run_modal_workflow(source: ModalRunRequest) -> dict[str, Any]:
    """Execute a validated request in its own bounded native child process.

    Raises:
        RuntimeError: Native solver failed or did not return valid output.
    """
    modal, _ = _select(source)
    _active_masses(source, modal)
    with tempfile.TemporaryDirectory(prefix='osmg-modal-') as temporary:
        directory = Path(temporary)
        input_file, output_file = directory / 'input.json', directory / 'output.json'
        input_file.write_text(source.model_dump_json(), encoding='utf-8')
        try:
            process = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    '-m',
                    'osmg.app.modal_workflow',
                    '--_worker',
                    str(input_file),
                    str(output_file),
                ],
                check=False,
                shell=False,
                capture_output=True,
                timeout=_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            msg = 'Modal native process timed out.'
            raise RuntimeError(msg) from exc
        if not output_file.is_file():
            msg = 'Native modal process failed without producing valid results.'
            raise RuntimeError(msg)
        payload = json.loads(output_file.read_text(encoding='utf-8'))
        if process.returncode != 0 or 'error' in payload:
            raise RuntimeError(payload.get('error', 'Native modal process failed.'))
        return payload['result']


def _worker(input_file: Path, output_file: Path) -> int:
    try:
        source = ModalRunRequest.model_validate_json(input_file.read_bytes())
        result_dir = input_file.parent / 'native'
        result_dir.mkdir()
        result = _execute_native(source, result_dir)
        output_file.write_text(
            json.dumps({'result': result}, allow_nan=False), encoding='utf-8'
        )
    except ValueError as exc:
        output_file.write_text(json.dumps({'error': str(exc)}), encoding='utf-8')
        return 1
    except Exception:  # noqa: BLE001
        output_file.write_text(
            json.dumps(
                {
                    'error': 'Native modal analysis failed. Check model restraints, active nodal masses, requested mode count and OpenSees installation.'
                }
            ),
            encoding='utf-8',
        )
        return 1
    return 0


def main() -> int:
    """Read a canonical model and run a named modal or spectrum case."""
    if len(sys.argv) == _WORKER_ARG_COUNT and sys.argv[1] == '--_worker':
        return _worker(Path(sys.argv[2]), Path(sys.argv[3]))
    parser = JsonArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--modal')
    selection.add_argument('--spectrum')
    parser.add_argument(
        '--relative',
        nargs=3,
        metavar=('NODE_I', 'NODE_J', 'DOF'),
        action='append',
        default=[],
    )
    try:
        args = parser.parse_args()
        source = ModalRunRequest(
            model=ModelInput.model_validate(read_model_project(args.model)),
            kind='modal' if args.modal is not None else 'spectrum',
            case_name=args.modal if args.modal is not None else args.spectrum,
            relative=[
                RelativeRequest(node_i=i, node_j=j, dof=int(dof))
                for i, j, dof in args.relative
            ],
        )
        result = run_modal_workflow(source)
        print(json.dumps(result, allow_nan=False))
    except CommandError as exc:
        return _report(exc)
    except (ValidationError, ValueError) as exc:
        return _report(
            CommandError(
                kind='invalid_modal_request', message=str(exc), status=EXIT_INPUT
            )
        )
    except (RuntimeError, OSError) as exc:
        return _report(
            CommandError(
                kind='modal_analysis_failed', message=str(exc), status=EXIT_SOLVER
            )
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
