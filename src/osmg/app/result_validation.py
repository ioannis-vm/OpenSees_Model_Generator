"""Shared checks that a native static result belongs to a complete request."""

from __future__ import annotations

import math

from osmg.app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    analyze_input_sha256,
    model_dimensions,
)


def verify_complete_result(request: AnalyzeRequest, result: AnalyzeResponse) -> None:
    """
    Verify execution identity, unit convention and full-load completion.

    Raises:
        ValueError: Native response does not correspond to a completed request.
    """
    provenance = result.provenance
    if (
        result.case_name != request.case_name
        or result.unit_system != request.units
        or len(result.steps) != request.steps
        or provenance is None
    ):
        msg = 'Solver result does not match the requested completed analysis.'
        raise ValueError(msg)
    if (
        provenance.input_sha256 != analyze_input_sha256(request)
        or provenance.completed_steps != request.steps
        or provenance.unit_system != request.units
        or provenance.status != 'succeeded'
        or not math.isclose(
            provenance.final_load_factor, 1.0, abs_tol=1e-8, rel_tol=0.0
        )
    ):
        msg = 'Solver result does not match the requested completed analysis.'
        raise ValueError(msg)

    _verify_named_vectors(request, result)


def _verify_named_vectors(request: AnalyzeRequest, result: AnalyzeResponse) -> None:
    """Reject missing/mislabeled topology or force vectors before publication.

    Raises:
        ValueError: The response topology or result labels do not match the model.
    """
    _, ndf = model_dimensions(request.dimensionality)
    nodes = {node.name: node.coordinates for node in request.nodes}
    actual_nodes = {node.name: node.coordinates for node in result.model.nodes}
    beam_names = {beam.name for beam in request.beams}
    continuum = {
        item.name: item.nodes for item in [*request.shells, *request.bricks]
    }
    expected_elements = {
        **{
            beam.name: ('ElasticBeamColumn', [beam.start, beam.end])
            for beam in request.beams
        },
        **{item.name: ('ShellMITC4', item.nodes) for item in request.shells},
        **{item.name: ('stdBrick', item.nodes) for item in request.bricks},
    }
    actual_elements = {
        item.name: (item.type, item.nodes) for item in result.model.elements
    }
    msg = (
        'Solver result topology or named response vectors do not match the request.'
    )
    if (
        actual_nodes != nodes
        or len(result.model.nodes) != len(nodes)
        or actual_elements != expected_elements
        or len(result.model.elements) != len(expected_elements)
    ):
        raise ValueError(msg)
    components = (
        {'Fx', 'Fy', 'Mz'}
        if request.dimensionality == '2D Frame'
        else {'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'}
    )
    for step in result.steps:
        if (
            set(step.displacements) != set(nodes)
            or set(step.reactions) != set(nodes)
            or any(len(values) != ndf for values in step.displacements.values())
            or any(len(values) != ndf for values in step.reactions.values())
        ):
            raise ValueError(msg)
        if set(step.member_forces) != beam_names or set(
            step.element_nodal_actions
        ) != set(continuum):
            raise ValueError(msg)
        if any(
            set(actions.i) != components or set(actions.j) != components
            for actions in step.member_forces.values()
        ):
            raise ValueError(msg)
        for name, actions in step.element_nodal_actions.items():
            if set(actions) != set(continuum[name]) or any(
                len(values) != ndf for values in actions.values()
            ):
                raise ValueError(msg)
        if (
            set(step.shell_point_responses) != {item.name for item in request.shells}
            or set(step.brick_point_responses)
            != {item.name for item in request.bricks}
            or any(
                [point.point for point in points] != list(range(1, 5))
                for points in step.shell_point_responses.values()
            )
            or any(
                [point.point for point in points] != list(range(1, 9))
                for points in step.brick_point_responses.values()
            )
        ):
            raise ValueError(msg)
