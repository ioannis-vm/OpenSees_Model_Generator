"""Isolated native retained-state sequence execution and headless command."""

from __future__ import annotations

import hashlib
import json
import subprocess  # noqa: S404
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Self
from uuid import uuid4

from pydantic import Field, ValidationError, model_validator

from osmg.app.cli import JsonArgumentParser, _report, read_model_project
from osmg.app.cli_errors import EXIT_INPUT, EXIT_SOLVER, CommandError
from osmg.app.model_document import model_sha256
from osmg.app.schemas import (
    MAX_CASES,
    MAX_MEMBER_STEPS,
    MAX_NODE_STEPS,
    MAX_STEPS,
    AnalyzeRequest,
    JsonModel,
    ModelInput,
    Name,
)
from osmg.core.common import NDF

if TYPE_CHECKING:
    from osmg.analysis.static_sequence import StaticSequenceResult
    from osmg.app.schemas import SequenceCaseInput
    from osmg.preprocessing.builder import ModelBuilder

_TIMEOUT_SECONDS = 90
_WORKER_ARG_COUNT = 4
StepCount = Annotated[int, Field(ge=1, le=MAX_STEPS)]


class SequenceRunRequest(JsonModel):
    """Transient execution settings for each ordered physical stage."""

    model: ModelInput
    case_name: Name
    steps: list[StepCount] = Field(min_length=1, max_length=MAX_CASES)

    def selected_case(self) -> SequenceCaseInput:
        """Return the unique named sequence, not a standalone static case.

        Raises:
            ValueError: Unknown sequence name.
        """
        for sequence in self.model.sequence_cases:
            if sequence.name == self.case_name:
                return sequence
        msg = f'Unknown sequence case {self.case_name!r}.'
        raise ValueError(msg)

    @model_validator(mode='after')
    def validate_run(self) -> Self:
        """Validate execution selection and cumulative bounded sample size.

        Raises:
            ValueError: Missing stage step counts or excessive sample count.
        """
        sequence = self.selected_case()
        if len(sequence.stages) != len(self.steps):
            msg = 'Provide exactly one step count per sequence stage.'
            raise ValueError(msg)
        model = self.model
        if model.shells or model.bricks or model.dimensionality == '3D Solid':
            msg = 'Retained-state sequences currently support frame members only; native shells and bricks are static-only.'
            raise ValueError(msg)
        # Share minimum solve-readiness checks with ordinary static execution.
        AnalyzeRequest.model_validate(
            {
                **model.model_dump(),
                'case_name': sequence.stages[0].case_name,
                'steps': 1,
            }
        )
        count = sum(self.steps)
        if (
            len(model.nodes) * count > MAX_NODE_STEPS
            or len(model.beams) * count > MAX_MEMBER_STEPS
        ):
            msg = 'Sequence exceeds cumulative node/member step sample limits.'
            raise ValueError(msg)
        return self


def _serialize_stages(
    result: StaticSequenceResult, builder: ModelBuilder
) -> list[dict[str, Any]]:
    from osmg.app.worker import _member_forces, _node_values  # noqa: PLC0415

    dofs = tuple(range(1, NDF[result.dimensionality] + 1))
    return [
        {
            'case_name': stage.stage.case_name,
            'load_scale': stage.stage.load_scale,
            'held_cases': list(stage.held_cases),
            'requested_steps': stage.stage.steps,
            'completed_steps': stage.completed_steps,
            'status': stage.status,
            'error': stage.error,
            'samples': [
                {
                    'load_factor': float(factor),
                    'displacements': _node_values(
                        stage.displacements, row, builder, dofs
                    ),
                    'reactions': _node_values(stage.reactions, row, builder, dofs),
                    'member_end_actions': {
                        name: actions.model_dump(mode='json')
                        for name, actions in _member_forces(
                            stage.member_end_actions,
                            row,
                            builder,
                            set(builder.members),
                        ).items()
                    },
                }
                for row, factor in enumerate(stage.displacements.index)
            ],
        }
        for stage in result.stages.values()
    ]


def _execute_native(source: SequenceRunRequest) -> dict[str, Any]:
    from osmg.analysis.static_sequence import (  # noqa: PLC0415
        StaticSequenceError,
        StaticStage,
        run_static_sequence,
    )
    from osmg.app.worker import _build  # noqa: PLC0415

    model = source.model
    sequence = source.selected_case()
    started = datetime.now(UTC).isoformat()
    builder = _build(model)
    native_stages = [
        StaticStage(stage.case_name, steps, stage.load_scale)
        for stage, steps in zip(sequence.stages, source.steps, strict=True)
    ]
    try:
        result = run_static_sequence(builder.load_cases, native_stages)
    except StaticSequenceError as exc:
        # The native implementation already wipes the domain and records only
        # complete converged samples. Preserve those even on stage failure.
        result = exc.results
    canonical_input = json.dumps(
        source.model_dump(mode='json'),
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )
    return {
        'schema_version': 1,
        'kind': 'sequence',
        'case_name': source.case_name,
        'unit_system': model.units,
        'model_sha256': model_sha256(model),
        'input_sha256': hashlib.sha256(canonical_input.encode('utf-8')).hexdigest(),
        'run_id': str(uuid4()),
        'status': 'succeeded' if result.succeeded else 'failed',
        'solver_version': result.solver_version,
        'started_utc': started,
        'finished_utc': datetime.now(UTC).isoformat(),
        'analysis_settings': result.analysis_settings,
        'stages': _serialize_stages(result, builder),
        'response_convention': (
            'Total native responses with prior stage loads held; '
            'local member resisting actions, not section-cut signs.'
        ),
    }


def run_sequence_workflow(source: SequenceRunRequest) -> dict[str, Any]:
    """Execute one sequence in an isolated bounded native process.

    Raises:
        RuntimeError: Worker timeout or inability to return a result.
        ValueError: Invalid native model or stage definition.
    """
    with tempfile.TemporaryDirectory(prefix='osmg-sequence-') as temporary:
        directory = Path(temporary)
        input_file, output_file = directory / 'input.json', directory / 'output.json'
        input_file.write_text(source.model_dump_json(), encoding='utf-8')
        try:
            process = subprocess.run(  # noqa: S603
                [
                    sys.executable,
                    '-m',
                    'osmg.app.sequence_workflow',
                    '--_worker',
                    str(input_file),
                    str(output_file),
                ],
                check=False,
                capture_output=True,
                timeout=_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            msg = 'Sequence native process timed out.'
            raise RuntimeError(msg) from exc
        if not output_file.is_file():
            msg = 'Native sequence process failed without producing valid results.'
            raise RuntimeError(msg)
        payload = json.loads(output_file.read_text(encoding='utf-8'))
        if process.returncode != 0 or 'error' in payload:
            message = payload.get('error', 'Native sequence process failed.')
            if payload.get('kind') == 'invalid_sequence':
                raise ValueError(message)
            raise RuntimeError(message)
        return payload['result']


def _worker(input_file: Path, output_file: Path) -> int:
    try:
        source = SequenceRunRequest.model_validate_json(input_file.read_bytes())
        result = _execute_native(source)
        output_file.write_text(
            json.dumps({'result': result}, allow_nan=False), encoding='utf-8'
        )
    except ValueError as exc:
        output_file.write_text(
            json.dumps({'kind': 'invalid_sequence', 'error': str(exc)}),
            encoding='utf-8',
        )
        return 1
    except Exception:  # noqa: BLE001
        output_file.write_text(
            json.dumps(
                {'error': 'Native retained-state sequence execution failed.'}
            ),
            encoding='utf-8',
        )
        return 1
    return 0


def main() -> int:
    """Read a model and execute a named sequence with ordered step counts."""
    if len(sys.argv) == _WORKER_ARG_COUNT and sys.argv[1] == '--_worker':
        return _worker(Path(sys.argv[2]), Path(sys.argv[3]))
    parser = JsonArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    try:
        args = parser.parse_args()
        source = SequenceRunRequest(
            model=ModelInput.model_validate(read_model_project(args.model)),
            case_name=args.sequence,
            steps=args.steps,
        )
        result = run_sequence_workflow(source)
        print(json.dumps(result, allow_nan=False))
        return 0 if result['status'] == 'succeeded' else EXIT_SOLVER
    except CommandError as exc:
        return _report(exc)
    except (ValidationError, ValueError) as exc:
        return _report(
            CommandError(
                kind='invalid_sequence_request', message=str(exc), status=EXIT_INPUT
            )
        )
    except (RuntimeError, OSError) as exc:
        return _report(
            CommandError(
                kind='sequence_analysis_failed', message=str(exc), status=EXIT_SOLVER
            )
        )


if __name__ == '__main__':
    raise SystemExit(main())
