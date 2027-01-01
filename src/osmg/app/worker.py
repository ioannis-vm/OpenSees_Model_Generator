"""Isolated native static solver worker (invoked only by the local API)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from osmg.app.schemas import (
    AnalysisProvenance,
    AnalyzeRequest,
    AnalyzeResponse,
    MemberEndActions,
    ModelInput,
    RenderElement,
    RenderModel,
    RenderNode,
    ResultStep,
    analyze_input_sha256,
)
from osmg.core.common import NDF
from osmg.preprocessing.builder import ModelBuilder

if TYPE_CHECKING:
    import pandas as pd


class InvalidModelError(ValueError):
    """Validation error from the model builder, without native file paths."""


def _build(request: ModelInput) -> ModelBuilder:
    builder = ModelBuilder(request.name, request.dimensionality, units=request.units)
    for node in request.nodes:
        builder.node(node.name, *node.coordinates)
    for section in request.sections:
        builder.elastic_section(**section.model_dump())
    for beam in request.beams:
        builder.beam(
            beam.name,
            beam.start,
            beam.end,
            beam.section,
            transf_type=beam.transf_type,
            angle=beam.angle,
        )
    for support in request.supports:
        builder.fix(support.node, *support.dofs)
    for case in request.cases:
        builder.static_case(case.name)
        nodal_loads, member_loads = request.resolved_case_loads(case)
        for name, values in nodal_loads.items():
            builder.nodal_load(case.name, name, *values)
        for name, values in member_loads.items():
            # Effective uniform pattern load vectors are in global axes.
            builder.member_udl(case.name, name, *values)
    return builder


def _node_values(
    table: pd.DataFrame, row: int, builder: ModelBuilder, dofs: tuple[int, ...]
) -> dict[str, list[float]]:
    data = table.iloc[row]
    return {
        name: [float(data.loc[node.uid, dof]) for dof in dofs]
        for name, node in builder.nodes.items()
    }


def _member_forces(
    table: pd.DataFrame, row: int, builder: ModelBuilder
) -> dict[str, MemberEndActions]:
    # The API creates exactly one native beam per named member.
    # Explicit labels are supplied by frame_end_actions, not inferred from
    # recorder column positions or relabeled as internal section forces.
    values = table.iloc[row]
    result = {}
    for name, assembly in builder.members.items():
        if len(assembly.elements) != 1:
            msg = f'Expected a single native beam for member {name!r}.'
            raise RuntimeError(msg)
        uid = next(iter(assembly.elements))
        result[name] = MemberEndActions.model_validate(
            {
                end: {
                    component: float(value)
                    for component, value in values.loc[uid, end].items()
                }
                for end in ('i', 'j')
            }
        )
    return result


def solve(request: AnalyzeRequest, directory: Path) -> AnalyzeResponse:
    """Run the selected named static case with real OSMG/OpenSees recorders.

    Raises:
        RuntimeError: A requested load step failed or its results are incomplete.
        InvalidModelError: Model builder rejects input values or references.
        TypeError: Native frame force recorder was not available.
    """
    # Import OpenSees only in the dedicated child process, never the API server.
    from osmg.analysis.frame_results import frame_end_actions  # noqa: PLC0415
    from osmg.analysis.recorders import ElementRecorder  # noqa: PLC0415
    from osmg.analysis.solver import (  # noqa: PLC0415
        AnalysisRegistry,
        AnalysisSettings,
        ops,
    )
    from osmg.analysis.workflow import (  # noqa: PLC0415
        NodeResultRequest,
        StaticCaseOptions,
    )

    run_id = uuid4().hex
    input_hash = analyze_input_sha256(request)
    try:
        builder = _build(request)
    except (ValueError, KeyError) as exc:
        raise InvalidModelError(str(exc)) from exc
    dofs = tuple(range(1, NDF[builder.model.dimensionality] + 1))
    nodes = tuple(node.uid for node in builder.nodes.values())
    registry = AnalysisRegistry(builder.load_cases)
    results = registry.run_static_batch(
        {
            request.case_name: StaticCaseOptions(
                num_steps=request.steps,
                settings=AnalysisSettings(disable_default_recorders=True),
                record_frame_end_actions=True,
            )
        },
        results_directory=directory,
        node_results=(
            NodeResultRequest('ui_displacements', nodes, dofs),
            NodeResultRequest('ui_reactions', nodes, dofs, response='reaction'),
        ),
        unit_system=request.units,
    )
    outcome = results.cases[request.case_name]
    analysis = outcome.analysis
    if outcome.status != 'succeeded' or analysis is None:
        msg = 'Static analysis did not converge.'
        raise RuntimeError(msg)
    displacement = analysis.recorders['ui_displacements'].get_data()
    reaction = analysis.recorders['ui_reactions'].get_data()
    recorder = analysis.recorders['frame_end_actions']
    if not isinstance(recorder, ElementRecorder):
        msg = 'Native frame end-action recorder was not available.'
        raise TypeError(msg)
    member_forces = frame_end_actions(recorder)
    if not member_forces.index.equals(displacement.index):
        msg = 'Frame end-action load steps do not match nodal results.'
        raise RuntimeError(msg)
    expected_factors = np.arange(1, request.steps + 1) / request.steps
    if (
        len(displacement) != len(reaction)
        or len(displacement) != request.steps
        or not reaction.index.equals(displacement.index)
        or not np.allclose(
            displacement.index.to_numpy(dtype=float),
            expected_factors,
            atol=1e-8,
            rtol=0.0,
        )
        or not all(
            np.isfinite(table.to_numpy(dtype=float)).all()
            for table in (displacement, reaction)
        )
    ):
        msg = 'The solver did not record all requested converged load steps.'
        raise RuntimeError(msg)
    named_nodes = {node.uid: name for name, node in builder.nodes.items()}
    model = RenderModel(
        nodes=[
            RenderNode(name=name, coordinates=list(node.coordinates))
            for name, node in builder.nodes.items()
        ],
        elements=[
            RenderElement(
                name=name,
                type=type(element).__name__,
                nodes=[named_nodes[node.uid] for node in element.nodes],
            )
            for name, assembly in builder.members.items()
            for element in assembly.elements.values()
        ],
    )
    steps = [
        ResultStep(
            label=f'Step {row + 1} (load factor {factor:.6g})',
            displacements=_node_values(displacement, row, builder, dofs),
            reactions=_node_values(reaction, row, builder, dofs),
            member_forces=_member_forces(member_forces, row, builder),
        )
        for row, factor in enumerate(expected_factors)
    ]
    manifest = json.loads(outcome.manifest_path.read_text(encoding='utf-8'))
    provenance = AnalysisProvenance(
        run_id=run_id,
        input_sha256=input_hash,
        topology_sha256=manifest['model']['topology_sha256'],
        solver_version=str(ops.version()),
        unit_system=request.units,
        started_utc=manifest['started_utc'],
        finished_utc=manifest['finished_utc'],
        completed_steps=len(displacement),
        final_load_factor=float(displacement.index[-1]),
        analysis_settings=manifest['analysis_settings'],
    )
    return AnalyzeResponse(
        case_name=request.case_name,
        unit_system=request.units,
        model=model,
        steps=steps,
        provenance=provenance,
    )


def main() -> int:
    """Analyze the private input file and write a structured worker result."""
    input_file, output_file = (Path(value) for value in sys.argv[1:])
    request = AnalyzeRequest.model_validate_json(input_file.read_bytes())
    try:
        result = solve(request, input_file.parent / 'results')
    except Exception as exc:  # noqa: BLE001
        # Keep paths and internal stack traces out of the HTTP response.
        # The workflow already checks convergence and full-load recorder data.
        if isinstance(exc, InvalidModelError):
            detail = f'Invalid model or load case: {exc!s}'
        else:
            detail = (
                'Static analysis failed. Check supports, member connectivity, '
                'units, and whether the model is stable.'
            )
        output_file.write_text(json.dumps({'error': detail}), encoding='utf-8')
        return 1
    output_file.write_text(
        json.dumps({'result': result.model_dump(mode='json')}, allow_nan=False),
        encoding='utf-8',
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
