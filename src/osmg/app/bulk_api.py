"""Pure model-only batch editing; shared by Studio and direct Python callers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import HTTPException
from pydantic import Field, FiniteFloat, ValidationError

from osmg.app.schemas import (
    MAX_BEAMS,
    MAX_NODES,
    JsonModel,
    ModelInput,
    Name,
    NodalLoadInput,
    SupportInput,
    model_dimensions,
)

if TYPE_CHECKING:
    from fastapi import FastAPI


class PatternNodalAssignment(JsonModel):
    """Explicit global load vector per selected node in an existing pattern."""

    pattern: Name
    mode: Literal['add', 'replace']
    values: list[FiniteFloat] = Field(min_length=3, max_length=6)


class AssignmentEdit(JsonModel):
    """Replace explicitly selected member sections and/or node restraints."""

    kind: Literal['assign']
    section: Name | None = None
    support_dofs: list[bool] | None = None
    nodal_load: PatternNodalAssignment | None = None


class ReplicateEdit(JsonModel):
    """Translate disconnected copies without welding or hidden assignments."""

    kind: Literal['replicate']
    offset: list[FiniteFloat] = Field(min_length=2, max_length=3)
    count: int = Field(ge=1, le=50)
    copy_supports: bool = False
    copy_loads: bool = False
    copy_masses: bool = False


class ModelEditRequest(JsonModel):
    """Immutable source snapshot, explicit names and one requested edit."""

    model: ModelInput
    nodes: list[Name] = Field(default_factory=list, max_length=MAX_NODES)
    members: list[Name] = Field(default_factory=list, max_length=MAX_BEAMS)
    operation: Annotated[AssignmentEdit | ReplicateEdit, Field(discriminator='kind')]


class ModelEditResponse(JsonModel):
    """One validated candidate model and the effective edited object names."""

    model: ModelInput
    selected_nodes: list[Name]
    selected_members: list[Name]


def _selected(request: ModelEditRequest) -> tuple[set[str], set[str]]:
    nodes, members = set(request.nodes), set(request.members)
    if len(nodes) != len(request.nodes) or len(members) != len(request.members):
        msg = 'Selection contains duplicate names.'
        raise ValueError(msg)
    if not nodes and not members:
        msg = 'Select at least one node or member.'
        raise ValueError(msg)
    if not nodes <= {node.name for node in request.model.nodes}:
        msg = 'Selection contains an unknown node.'
        raise ValueError(msg)
    if not members <= {beam.name for beam in request.model.beams}:
        msg = 'Selection contains an unknown member.'
        raise ValueError(msg)
    return nodes, members


def _assign(
    model: ModelInput, nodes: set[str], members: set[str], operation: AssignmentEdit
) -> None:
    if (
        operation.section is None
        and operation.support_dofs is None
        and operation.nodal_load is None
    ):
        msg = 'Specify a section, restraint, or nodal load assignment.'
        raise ValueError(msg)
    if operation.section is not None:
        if not members or operation.section not in {s.name for s in model.sections}:
            msg = 'Section assignment requires selected members and an existing section.'
            raise ValueError(msg)
        for member in model.beams:
            if member.name in members:
                member.section = operation.section
    if operation.support_dofs is not None:
        _, ndf = model_dimensions(model.dimensionality)
        if not nodes or len(operation.support_dofs) != ndf:
            msg = 'Support assignment requires selected nodes and one flag per DOF.'
            raise ValueError(msg)
        model.supports = [s for s in model.supports if s.node not in nodes]
        if any(operation.support_dofs):
            model.supports.extend(
                SupportInput(node=node.name, dofs=list(operation.support_dofs))
                for node in model.nodes
                if node.name in nodes
            )

    if operation.nodal_load is not None:
        _assign_nodal_load(model, nodes, operation.nodal_load)


def _assign_nodal_load(
    model: ModelInput, nodes: set[str], operation: PatternNodalAssignment
) -> None:
    _, ndf = model_dimensions(model.dimensionality)
    pattern = next(
        (p for p in model.load_patterns if p.name == operation.pattern), None
    )
    if pattern is None:
        msg = 'Nodal load assignment requires an existing reusable load pattern.'
        raise ValueError(msg)
    if not nodes or len(operation.values) != ndf:
        msg = 'Nodal load assignment requires selected nodes and one signed value per DOF.'
        raise ValueError(msg)
    if operation.mode == 'replace':
        pattern.loads = [load for load in pattern.loads if load.node not in nodes]
    pattern.loads.extend(
        NodalLoadInput(node=node.name, values=list(operation.values))
        for node in model.nodes
        if node.name in nodes
    )


def _new_name(name: str, index: int, occupied: set[str]) -> str:
    generated = f'{name}.R{index}'
    if generated in occupied:
        msg = f'Replication name collision: {generated!r}. Rename an object first.'
        raise ValueError(msg)
    occupied.add(generated)
    return generated


def _replicate(
    model: ModelInput, nodes: set[str], members: set[str], operation: ReplicateEdit
) -> tuple[list[str], list[str]]:
    ndm, _ = model_dimensions(model.dimensionality)
    if len(operation.offset) != ndm or not any(operation.offset):
        msg = 'Replication requires a nonzero offset with one component per axis.'
        raise ValueError(msg)
    selected_beams = [b for b in model.beams if b.name in members]
    for beam in selected_beams:
        nodes.update((beam.start, beam.end))
    selected_nodes = [n for n in model.nodes if n.name in nodes]
    if (
        len(model.nodes) + len(nodes) * operation.count > MAX_NODES
        or len(model.beams) + len(members) * operation.count > MAX_BEAMS
    ):
        msg = 'Replicated model would exceed the model object limits.'
        raise ValueError(msg)

    original = model.model_copy(deep=True)
    coordinates = {tuple(n.coordinates) for n in model.nodes}
    node_names = {n.name for n in model.nodes}
    beam_names = {b.name for b in model.beams}
    created_nodes: list[str] = []
    created_members: list[str] = []
    for index in range(1, operation.count + 1):
        node_map: dict[str, str] = {}
        beam_map: dict[str, str] = {}
        for node in selected_nodes:
            name = _new_name(node.name, index, node_names)
            point = tuple(
                x + index * dx
                for x, dx in zip(node.coordinates, operation.offset, strict=True)
            )
            if not all(math.isfinite(x) for x in point) or point in coordinates:
                msg = 'Translated node coincides exactly with an existing or new node, or overflows. No welding is performed.'
                raise ValueError(msg)
            coordinates.add(point)
            node_map[node.name] = name
            model.nodes.append(
                node.model_copy(update={'name': name, 'coordinates': list(point)})
            )
            created_nodes.append(name)
        for beam in selected_beams:
            name = _new_name(beam.name, index, beam_names)
            beam_map[beam.name] = name
            model.beams.append(
                beam.model_copy(
                    update={
                        'name': name,
                        'start': node_map[beam.start],
                        'end': node_map[beam.end],
                    }
                )
            )
            created_members.append(name)
        _copy_assignments(model, original, operation, node_map, beam_map)
    return created_nodes, created_members


def _copy_assignments(
    model: ModelInput,
    original: ModelInput,
    operation: ReplicateEdit,
    node_map: dict[str, str],
    beam_map: dict[str, str],
) -> None:
    if operation.copy_supports:
        model.supports.extend(
            support.model_copy(update={'node': node_map[support.node]})
            for support in original.supports
            if support.node in node_map
        )
    if operation.copy_loads:
        for target, source in zip(
            [*model.cases, *model.load_patterns],
            [*original.cases, *original.load_patterns],
            strict=True,
        ):
            target.loads.extend(
                load.model_copy(update={'node': node_map[load.node]})
                for load in source.loads
                if load.node in node_map
            )
            target.member_loads.extend(
                load.model_copy(update={'member': beam_map[load.member]})
                for load in source.member_loads
                if load.member in beam_map
            )
    if operation.copy_masses:
        for target, source in zip(
            model.mass_sources, original.mass_sources, strict=True
        ):
            target.masses.extend(
                mass.model_copy(update={'node': node_map[mass.node]})
                for mass in source.masses
                if mass.node in node_map
            )


def edit_model(request: ModelEditRequest) -> ModelEditResponse:
    """Return a new validated model; never mutate the input or store results.

    Raises:
        ValueError: Replication is only supported for frame-only models.
    """
    if isinstance(request.operation, ReplicateEdit) and (
        request.model.shells
        or request.model.bricks
        or request.model.dimensionality == '3D Solid'
    ):
        msg = 'Linear replication currently supports frame-only models. Native element connectivity cannot be copied here.'
        raise ValueError(msg)
    nodes, members = _selected(request)
    model = request.model.model_copy(deep=True)
    if isinstance(request.operation, AssignmentEdit):
        _assign(model, nodes, members, request.operation)
        node_names, beam_names = sorted(nodes), sorted(members)
    else:
        node_names, beam_names = _replicate(model, nodes, members, request.operation)
    # Revalidate all fields and references after cloning; model_copy does not
    # run validators. This also enforces load and mass assignment limits.
    validated = ModelInput.model_validate(model.model_dump())
    return ModelEditResponse(
        model=validated, selected_nodes=node_names, selected_members=beam_names
    )


def register_bulk_routes(application: FastAPI) -> None:
    """Expose the pure operation without a solver worker or revision side effect."""

    @application.post(
        '/api/model-edit',
        response_model=ModelEditResponse,
        response_model_exclude_none=True,
    )
    def model_edit(request: ModelEditRequest) -> ModelEditResponse:
        try:
            return edit_model(request)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
