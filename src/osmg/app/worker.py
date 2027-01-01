"""Isolated native static solver worker (invoked only by the local API)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np

from osmg.app.brick_responses import brick_point_responses
from osmg.app.schemas import (
    AnalysisProvenance,
    AnalyzeRequest,
    AnalyzeResponse,
    BrickPointResponse,
    MemberEndActions,
    ModelInput,
    RenderElement,
    RenderModel,
    RenderNode,
    ResultStep,
    ShellPointResponse,
    analyze_input_sha256,
)
from osmg.app.shell_responses import shell_point_responses
from osmg.core.common import NDF
from osmg.model_objects.element import GenericElement, NativeDependency
from osmg.preprocessing.builder import ModelBuilder

if TYPE_CHECKING:
    import pandas as pd

    from osmg.analysis.solver import Analysis


class InvalidModelError(ValueError):
    """Validation error from the model builder, without native file paths."""


def _build(request: ModelInput) -> ModelBuilder:
    dimensionality = (
        '3D Truss'
        if request.dimensionality == '3D Solid'
        else request.dimensionality
    )
    builder = ModelBuilder(request.name, dimensionality, units=request.units)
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
    shell_sections = {
        section.name: NativeDependency(
            'section',
            'ElasticMembranePlateSection',
            index,
            (section.e_mod, section.poisson, section.thickness, 0.0),
        )
        for index, section in enumerate(request.shell_sections, 1)
    }
    solid_materials = {
        material.name: NativeDependency(
            'nDMaterial',
            'ElasticIsotropic',
            index,
            (material.e_mod, material.poisson),
        )
        for index, material in enumerate(request.solid_materials, 1)
    }
    for shell in request.shells:
        dependency = shell_sections[shell.section]
        element = GenericElement(
            builder.model.uid_generator,
            [builder.nodes[name] for name in shell.nodes],
            'ShellMITC4',
            (dependency.tag,),
            dependencies=(dependency,),
            required_ndm=3,
            required_ndf=6,
            render_faces=((0, 1, 2, 3),),
        )
        builder.add_element(shell.name, element)
    for brick in request.bricks:
        dependency = solid_materials[brick.material]
        element = GenericElement(
            builder.model.uid_generator,
            [builder.nodes[name] for name in brick.nodes],
            'stdBrick',
            (dependency.tag,),
            dependencies=(dependency,),
            required_ndm=3,
            required_ndf=3,
            render_faces=(
                (0, 3, 2, 1),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ),
        )
        builder.add_element(brick.name, element)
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
    table: pd.DataFrame, row: int, builder: ModelBuilder, names: set[str]
) -> dict[str, MemberEndActions]:
    # The API creates exactly one native beam per named member.
    # Explicit labels are supplied by frame_end_actions, not inferred from
    # recorder column positions or relabeled as internal section forces.
    values = table.iloc[row]
    result = {}
    for name, assembly in builder.members.items():
        if name not in names:
            continue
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


def _element_actions(
    table: pd.DataFrame,
    row: int,
    builder: ModelBuilder,
    names: set[str],
    dofs: tuple[int, ...],
) -> dict[str, dict[str, list[float]]]:
    data = table.iloc[row]
    node_names = {node.uid: name for name, node in builder.nodes.items()}
    result = {}
    for name in sorted(names):
        element = next(iter(builder.members[name].elements.values()))
        values = data.loc[element.uid].to_numpy(dtype=float)
        if len(values) != len(element.nodes) * len(dofs):
            msg = f'Invalid native nodal action count for {name!r}.'
            raise RuntimeError(msg)
        result[name] = {
            node_names[node.uid]: values[
                i * len(dofs) : (i + 1) * len(dofs)
            ].tolist()
            for i, node in enumerate(element.nodes)
        }
    return result


def _point_tables(
    analysis: Analysis, request: AnalyzeRequest, displacement: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    names = (
        ['shell_resultants', 'shell_deformations'] if request.shells else []
    ) + (['brick_stresses', 'brick_strains'] if request.bricks else [])
    tables = {name: analysis.recorders[name].get_data() for name in names}
    if any(not table.index.equals(displacement.index) for table in tables.values()):
        msg = 'Native integration-point load steps do not match nodal results.'
        raise RuntimeError(msg)
    return tables


def _point_results(
    tables: dict[str, pd.DataFrame],
    row: int,
    builder: ModelBuilder,
    request: AnalyzeRequest,
) -> tuple[dict[str, list[ShellPointResponse]], dict[str, list[BrickPointResponse]]]:
    rows = {name: table.iloc[row] for name, table in tables.items()}

    def values(table: str, uid: int) -> list[float]:
        return rows[table].loc[uid].to_numpy(dtype=float).tolist()

    shells = {}
    for shell in request.shells:
        uid = next(iter(builder.members[shell.name].elements))
        shells[shell.name] = [
            ShellPointResponse.model_validate(point)
            for point in shell_point_responses(
                values('shell_resultants', uid), values('shell_deformations', uid)
            )
        ]
    bricks = {}
    for brick in request.bricks:
        uid = next(iter(builder.members[brick.name].elements))
        bricks[brick.name] = [
            BrickPointResponse.model_validate(point)
            for point in brick_point_responses(
                values('brick_stresses', uid), values('brick_strains', uid)
            )
        ]
    return shells, bricks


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
                record_frame_end_actions=bool(request.beams),
                record_element_nodal_actions=bool(request.shells or request.bricks),
                record_element_point_responses=bool(
                    request.shells or request.bricks
                ),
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
    member_forces = None
    if request.beams:
        recorder = analysis.recorders['frame_end_actions']
        if not isinstance(recorder, ElementRecorder):
            msg = 'Native frame end-action recorder was not available.'
            raise TypeError(msg)
        member_forces = frame_end_actions(recorder)
        if not member_forces.index.equals(displacement.index):
            msg = 'Frame end-action load steps do not match nodal results.'
            raise RuntimeError(msg)
    element_actions = None
    if request.shells or request.bricks:
        element_actions = analysis.recorders['element_nodal_actions'].get_data()
        if not element_actions.index.equals(displacement.index):
            msg = 'Native element action load steps do not match nodal results.'
            raise RuntimeError(msg)
    point_tables = _point_tables(analysis, request, displacement)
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
                type=element.native_name
                if isinstance(element, GenericElement)
                else type(element).__name__,
                nodes=[named_nodes[node.uid] for node in element.nodes],
            )
            for name, assembly in builder.members.items()
            for element in assembly.elements.values()
        ],
    )
    steps = []
    for row, factor in enumerate(expected_factors):
        shell_points, brick_points = _point_results(
            point_tables, row, builder, request
        )
        steps.append(
            ResultStep(
                label=f'Step {row + 1} (load factor {factor:.6g})',
                displacements=_node_values(displacement, row, builder, dofs),
                reactions=_node_values(reaction, row, builder, dofs),
                member_forces=_member_forces(
                    member_forces,
                    row,
                    builder,
                    {beam.name for beam in request.beams},
                )
                if member_forces is not None
                else {},
                element_nodal_actions=_element_actions(
                    element_actions,
                    row,
                    builder,
                    {elem.name for elem in [*request.shells, *request.bricks]},
                    dofs,
                )
                if element_actions is not None
                else {},
                shell_point_responses=shell_points,
                brick_point_responses=brick_points,
            )
        )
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
