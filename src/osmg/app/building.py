"""A bounded, explicit orthogonal building-frame recipe for the headless API.

This is a model-generation convenience, not a structural design or code-load
generator. It emits the same AnalyzeRequest as the editor and CLI.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Annotated, Literal

from pydantic import Field, FiniteFloat, StringConstraints

from osmg.app.schemas import (
    MAX_BEAMS,
    MAX_CASES,
    MAX_LOADS,
    MAX_NODES,
    MAX_SECTIONS,
    MAX_STEPS,
    AnalyzeRequest,
    BeamInput,
    CaseInput,
    JsonModel,
    Name,
    NodalLoadInput,
    NodeInput,
    SectionInput,
    SupportInput,
    UnitSystem,
)

# These labels are embedded in generated IDs. Excluding "." makes
# N.<level>.<x-grid>.<y-grid> unambiguous; bounded lengths fit the API IDs.
GridLabel = Annotated[
    str,
    StringConstraints(min_length=1, max_length=20, pattern=r'^[A-Za-z0-9_-]+$'),
]


class GridLine(JsonModel):
    """Named X or Y grid ordinate in the declared length units."""

    name: GridLabel
    coordinate: FiniteFloat


class Level(JsonModel):
    """Named level elevation (the first supplied level is the base)."""

    name: GridLabel
    elevation: FiniteFloat


class StorySections(JsonModel):
    """Optional section-name overrides for members ending at this level."""

    level: GridLabel
    columns: Name | None = None
    beams_x: Name | None = None
    beams_y: Name | None = None


class FloorForce(JsonModel):
    """Signed global floor force, with an explicitly selected distribution.

    total_equal: values are total force, shared equally by floor nodes.
    total_tributary_area: total force divided by rectangular tributary areas.
    per_area: values are force per area, multiplied by those areas.
    None of these implies a diaphragm, mass, self-weight or a code coefficient.
    """

    level: GridLabel
    basis: Literal['total_equal', 'total_tributary_area', 'per_area']
    values: list[FiniteFloat] = Field(min_length=3, max_length=3)


class GridPointLoad(JsonModel):
    """Explicit signed load at a named grid intersection (Fx,Fy,Fz,Mx,My,Mz)."""

    level: GridLabel
    x: GridLabel
    y: GridLabel
    values: list[FiniteFloat] = Field(min_length=6, max_length=6)


class BuildingCase(JsonModel):
    """An independent named case with explicitly declared nodal loads."""

    name: Name
    floor_forces: list[FloorForce] = Field(max_length=MAX_NODES)
    point_loads: list[GridPointLoad] = Field(
        default_factory=list, max_length=MAX_NODES
    )


class BuildingInput(JsonModel):
    """Recipe input for complete rectangular 3D frame grids.

    Every elevated level has X and Y beams at adjacent grid intersections
    and vertical columns to the level below. There are no base-level beams.
    All base nodes receive the specified six restraint flags. Every member
    uses the canonical elastic frame section properties and native solver
    formulation. Specify a consistent unit convention; no conversion occurs.
    """

    name: Name
    units: UnitSystem
    x_grid: list[GridLine] = Field(min_length=2, max_length=MAX_NODES)
    y_grid: list[GridLine] = Field(min_length=2, max_length=MAX_NODES)
    levels: list[Level] = Field(min_length=2, max_length=MAX_NODES)
    sections: list[SectionInput] = Field(min_length=1, max_length=MAX_SECTIONS)
    columns: Name
    beams_x: Name
    beams_y: Name
    story_sections: list[StorySections] = Field(
        default_factory=list, max_length=MAX_NODES
    )
    base_dofs: list[bool] = Field(min_length=6, max_length=6)
    cases: list[BuildingCase] = Field(min_length=1, max_length=MAX_CASES)
    case_name: Name
    steps: int = Field(default=1, ge=1, le=MAX_STEPS)


def node_name(level: str, x: str, y: str) -> str:
    """Return the deterministic ID of a grid intersection."""
    return f'N.{level}.{x}.{y}'


def _ordered(names: list[str], coordinates: list[float], kind: str) -> None:
    if len(set(names)) != len(names):
        msg = f'{kind} names must be unique.'
        raise ValueError(msg)
    if any(
        not math.isfinite(b - a) or b - a <= 0.0 for a, b in pairwise(coordinates)
    ):
        msg = f'{kind} coordinates must be strictly increasing and finite in span.'
        raise ValueError(msg)


def _tributary_widths(grid: list[GridLine]) -> dict[str, float]:
    coords = [line.coordinate for line in grid]
    spans = [b - a for a, b in pairwise(coords)]
    return {
        line.name: (
            (spans[i - 1] / 2.0 if i else 0.0)
            + (spans[i] / 2.0 if i < len(spans) else 0.0)
        )
        for i, line in enumerate(grid)
    }


def _validate_recipe(spec: BuildingInput) -> None:
    _ordered(
        [x.name for x in spec.x_grid], [x.coordinate for x in spec.x_grid], 'X grid'
    )
    _ordered(
        [y.name for y in spec.y_grid], [y.coordinate for y in spec.y_grid], 'Y grid'
    )
    _ordered(
        [z.name for z in spec.levels], [z.elevation for z in spec.levels], 'Level'
    )
    nx, ny, nz = len(spec.x_grid), len(spec.y_grid), len(spec.levels)
    n_floor_nodes = nx * ny
    node_count = n_floor_nodes * nz
    member_count = (nz - 1) * (n_floor_nodes + (nx - 1) * ny + nx * (ny - 1))
    if node_count > MAX_NODES or member_count > MAX_BEAMS:
        msg = (
            f'Expanded grid has {node_count} nodes and {member_count} members; '
            f'limits are {MAX_NODES} and {MAX_BEAMS}.'
        )
        raise ValueError(msg)
    contributions = sum(
        len(case.floor_forces) * n_floor_nodes + len(case.point_loads)
        for case in spec.cases
    )
    if contributions > MAX_LOADS:
        msg = f'Expanded load contributions exceed the recipe limit ({MAX_LOADS}).'
        raise ValueError(msg)
    if not any(spec.base_dofs):
        msg = 'Base restraint flags must restrain at least one degree of freedom.'
        raise ValueError(msg)
    level_names = {level.name for level in spec.levels[1:]}
    overrides = [item.level for item in spec.story_sections]
    if len(set(overrides)) != len(overrides) or not set(overrides) <= level_names:
        msg = 'Story section overrides must identify distinct elevated levels.'
        raise ValueError(msg)
    sections = {section.name for section in spec.sections}
    requested = {spec.columns, spec.beams_x, spec.beams_y}
    for item in spec.story_sections:
        requested.update(
            value
            for value in (item.columns, item.beams_x, item.beams_y)
            if value is not None
        )
    if not requested <= sections:
        msg = f'Unknown frame section(s): {sorted(requested - sections)}.'
        raise ValueError(msg)
    if any(
        floor.level not in level_names
        for case in spec.cases
        for floor in case.floor_forces
    ):
        msg = 'Floor forces must reference elevated levels; use point loads at the base.'
        raise ValueError(msg)


def _members(spec: BuildingInput) -> list[BeamInput]:
    members: list[BeamInput] = []
    overrides = {item.level: item for item in spec.story_sections}
    for lower, upper in pairwise(spec.levels):
        level = upper.name
        override = overrides.get(level)
        column_section = (override.columns if override else None) or spec.columns
        x_section = (override.beams_x if override else None) or spec.beams_x
        y_section = (override.beams_y if override else None) or spec.beams_y
        for x in spec.x_grid:
            members.extend(
                BeamInput(
                    name=f'C.{level}.{x.name}.{y.name}',
                    start=node_name(lower.name, x.name, y.name),
                    end=node_name(level, x.name, y.name),
                    section=column_section,
                )
                for y in spec.y_grid
            )
        for x1, x2 in pairwise(spec.x_grid):
            members.extend(
                BeamInput(
                    name=f'BX.{level}.{x1.name}.{y.name}',
                    start=node_name(level, x1.name, y.name),
                    end=node_name(level, x2.name, y.name),
                    section=x_section,
                )
                for y in spec.y_grid
            )
        for x in spec.x_grid:
            for y1, y2 in pairwise(spec.y_grid):
                members.append(
                    BeamInput(
                        name=f'BY.{level}.{x.name}.{y1.name}',
                        start=node_name(level, x.name, y1.name),
                        end=node_name(level, x.name, y2.name),
                        section=y_section,
                    )
                )
    return members


def _add_load(
    values_by_node: dict[str, list[float]], name: str, values: list[float]
) -> None:
    total = [
        a + b
        for a, b in zip(values_by_node.get(name, [0.0] * 6), values, strict=True)
    ]
    if not all(math.isfinite(value) for value in total):
        msg = f'Nonfinite expanded load at {name!r}.'
        raise ValueError(msg)
    values_by_node[name] = total


def _cases(spec: BuildingInput, known_nodes: set[str]) -> list[CaseInput]:
    widths_x = _tributary_widths(spec.x_grid)
    widths_y = _tributary_widths(spec.y_grid)
    areas = {
        (x, y): wx * wy for x, wx in widths_x.items() for y, wy in widths_y.items()
    }
    # The spans/areas must be finite and nonzero for the tributary recipes.
    if not all(math.isfinite(area) and area > 0.0 for area in areas.values()):
        msg = 'Rectangular tributary areas must be finite and positive.'
        raise ValueError(msg)
    total_area = (spec.x_grid[-1].coordinate - spec.x_grid[0].coordinate) * (
        spec.y_grid[-1].coordinate - spec.y_grid[0].coordinate
    )
    if not math.isfinite(total_area) or total_area <= 0.0:
        msg = 'Total rectangular floor area must be finite and positive.'
        raise ValueError(msg)
    result: list[CaseInput] = []
    for case in spec.cases:
        values_by_node: dict[str, list[float]] = {}
        for floor in case.floor_forces:
            for (x, y), area in areas.items():
                if floor.basis == 'total_equal':
                    multiplier = 1.0 / len(areas)
                elif floor.basis == 'total_tributary_area':
                    multiplier = area / total_area
                else:
                    multiplier = area
                _add_load(
                    values_by_node,
                    node_name(floor.level, x, y),
                    [*(value * multiplier for value in floor.values), 0.0, 0.0, 0.0],
                )
        for load in case.point_loads:
            name = node_name(load.level, load.x, load.y)
            if name not in known_nodes:
                msg = (
                    f'Point load references an unknown grid intersection: {name!r}.'
                )
                raise ValueError(msg)
            _add_load(values_by_node, name, load.values)
        result.append(
            CaseInput(
                name=case.name,
                loads=[
                    NodalLoadInput(node=name, values=values)
                    for name, values in values_by_node.items()
                ],
            )
        )
    return result


def building_frame(spec: BuildingInput) -> AnalyzeRequest:
    """Expand an explicit recipe into the canonical structured analysis request.

    No automatic self-weight, mass, member loads, design checks, code load
    factors or load combinations are generated. Section weight metadata does
    not create loads. Loads declared multiple times at a node in one case are
    added. Cases are independent. The canonical API validates the final model
    and the existing native solver performs the analysis. Invalid geometry,
    assignments, loads or expansion limits are rejected before analysis.
    """
    _validate_recipe(spec)
    nodes = [
        NodeInput(
            name=node_name(level.name, x.name, y.name),
            coordinates=[x.coordinate, y.coordinate, level.elevation],
        )
        for level in spec.levels
        for x in spec.x_grid
        for y in spec.y_grid
    ]
    supports = [
        SupportInput(
            node=node_name(spec.levels[0].name, x.name, y.name),
            dofs=spec.base_dofs.copy(),
        )
        for x in spec.x_grid
        for y in spec.y_grid
    ]
    return AnalyzeRequest(
        name=spec.name,
        dimensionality='3D Frame',
        units=spec.units,
        nodes=nodes,
        sections=spec.sections,
        beams=_members(spec),
        supports=supports,
        cases=_cases(spec, {node.name for node in nodes}),
        case_name=spec.case_name,
        steps=spec.steps,
    )
