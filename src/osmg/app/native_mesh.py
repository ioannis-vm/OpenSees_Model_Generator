"""Pure structured mesh creation in a compatible native element domain."""

from __future__ import annotations

import math
from itertools import pairwise, product
from math import prod
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import HTTPException
from pydantic import Field, FiniteFloat

from osmg.app.schemas import (
    MAX_BEAMS,
    MAX_NODES,
    BrickInput,
    JsonModel,
    ModelInput,
    Name,
    NodeInput,
    Positive,
    ShellInput,
)

if TYPE_CHECKING:
    from fastapi import FastAPI

Subdivision = Annotated[int, Field(ge=1, le=MAX_NODES)]
Vector = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]


class ShellMesh(JsonModel):
    """Generate a planar rectangular shell mesh along two positive axes."""

    kind: Literal['shell']
    origin: Vector
    spans: list[Positive] = Field(min_length=2, max_length=2)
    subdivisions: list[Subdivision] = Field(min_length=2, max_length=2)
    plane: Literal['XY', 'XZ', 'YZ']
    property_name: Name
    prefix: Name
    reuse_existing_nodes: bool = False


class BrickMesh(JsonModel):
    """Generate a rectangular solid mesh along positive X, Y and Z."""

    kind: Literal['brick']
    origin: Vector
    spans: list[Positive] = Field(min_length=3, max_length=3)
    subdivisions: list[Subdivision] = Field(min_length=3, max_length=3)
    property_name: Name
    prefix: Name
    reuse_existing_nodes: bool = False


class NativeMeshRequest(JsonModel):
    """Immutable model and one explicitly specified mesh operation."""

    model: ModelInput
    mesh: Annotated[ShellMesh | BrickMesh, Field(discriminator='kind')]


class NativeMeshResponse(JsonModel):
    """Validated candidate plus names of created/reused entities."""

    model: ModelInput
    created_nodes: list[Name]
    reused_nodes: list[Name]
    created_elements: list[Name]


def _ordinate(start: float, span: float, divisions: int) -> list[float]:
    values = [start + span * (i / divisions) for i in range(divisions + 1)]
    if not all(map(math.isfinite, values)) or any(
        a >= b for a, b in pairwise(values)
    ):
        msg = 'Mesh coordinates must remain finite and strictly increasing at model precision.'
        raise ValueError(msg)
    return values


def _name(prefix: str, symbol: str, index: tuple[int, ...]) -> str:
    return prefix + '.' + symbol + '.' + '.'.join(map(str, index))


def _validate_domain(model: ModelInput, mesh: ShellMesh | BrickMesh) -> None:
    if isinstance(mesh, ShellMesh):
        if model.dimensionality != '3D Frame':
            msg = 'Shell meshes require a 3D Frame domain.'
            raise ValueError(msg)
        properties = model.shell_sections
    else:
        if model.dimensionality != '3D Solid':
            msg = 'Brick meshes require a 3D Solid domain.'
            raise ValueError(msg)
        properties = model.solid_materials
    if mesh.property_name not in {p.name for p in properties}:
        msg = 'Select an existing compatible section or material.'
        raise ValueError(msg)
    count_nodes = prod(n + 1 for n in mesh.subdivisions)
    count_elements = prod(mesh.subdivisions)
    if (
        count_nodes > MAX_NODES
        or count_elements + len(model.beams) + len(model.shells) + len(model.bricks)
        > MAX_BEAMS
    ):
        msg = 'Mesh exceeds the permitted model node or element limit.'
        raise ValueError(msg)
    if not mesh.reuse_existing_nodes and count_nodes + len(model.nodes) > MAX_NODES:
        msg = 'Mesh exceeds the permitted model node limit.'
        raise ValueError(msg)


def _mesh_nodes(
    model: ModelInput, mesh: ShellMesh | BrickMesh
) -> tuple[dict[tuple[int, ...], str], list[str], list[str]]:
    axes = (
        [0, 1, 2]
        if isinstance(mesh, BrickMesh)
        else ['XYZ'.index(a) for a in mesh.plane]
    )
    ordinates = [
        _ordinate(mesh.origin[axis], span, div)
        for axis, span, div in zip(axes, mesh.spans, mesh.subdivisions, strict=True)
    ]
    coincident: dict[tuple[float, ...], list[str]] = {}
    for node in model.nodes:
        coincident.setdefault(tuple(node.coordinates), []).append(node.name)
    occupied = {node.name for node in model.nodes}
    created, reused = [], []
    grid = {}
    for index in product(*(range(n + 1) for n in mesh.subdivisions)):
        point = list(mesh.origin)
        for axis, coordinates, i in zip(axes, ordinates, index, strict=True):
            point[axis] = coordinates[i]
        matches = coincident.get(tuple(point), [])
        if matches:
            if not mesh.reuse_existing_nodes or len(matches) != 1:
                msg = f'Coincident existing node(s) at {point}; explicit unambiguous reuse is required.'
                raise ValueError(msg)
            name = matches[0]
            reused.append(name)
        else:
            name = _name(mesh.prefix, 'N', index)
            if name in occupied:
                msg = f'Mesh node name already exists: {name!r}.'
                raise ValueError(msg)
            if len(model.nodes) >= MAX_NODES:
                msg = 'Mesh exceeds the permitted model node limit.'
                raise ValueError(msg)
            model.nodes.append(NodeInput(name=name, coordinates=point))
            occupied.add(name)
            created.append(name)
        grid[index] = name
    return grid, created, reused


def create_native_mesh(request: NativeMeshRequest) -> NativeMeshResponse:
    """Generate a pure atomic candidate without solving or assigning loads.

    Raises:
        ValueError: Incompatible domain, invalid mesh, coincidence or name collision.
    """
    mesh = request.mesh
    model = request.model.model_copy(deep=True)
    _validate_domain(model, mesh)
    grid, created_nodes, reused_nodes = _mesh_nodes(model, mesh)
    occupied = {elem.name for elem in [*model.beams, *model.shells, *model.bricks]}
    created_elements = []
    for index in product(*(range(n) for n in mesh.subdivisions)):
        name = _name(mesh.prefix, 'E', index)
        if name in occupied:
            msg = f'Mesh element name already exists: {name!r}.'
            raise ValueError(msg)
        i, j = index[:2]
        if isinstance(mesh, ShellMesh):
            nodes = [
                grid[p] for p in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            ]
            model.shells.append(
                ShellInput(name=name, nodes=nodes, section=mesh.property_name)
            )
        else:
            k = index[2]
            nodes = [
                grid[a, b, c]
                for c in (k, k + 1)
                for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            ]
            model.bricks.append(
                BrickInput(name=name, nodes=nodes, material=mesh.property_name)
            )
        created_elements.append(name)
    return NativeMeshResponse(
        model=ModelInput.model_validate(model.model_dump()),
        created_nodes=created_nodes,
        reused_nodes=reused_nodes,
        created_elements=created_elements,
    )


def register_native_mesh_routes(application: FastAPI) -> None:
    """Expose candidate generation; never mutate the revision store."""

    @application.post('/api/native-mesh', response_model=NativeMeshResponse)
    def native_mesh(request: NativeMeshRequest) -> NativeMeshResponse:
        try:
            return create_native_mesh(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
