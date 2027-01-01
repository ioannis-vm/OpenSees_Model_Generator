"""Validated, JSON-only data exchange for the frame editing application."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_NODES = 1000
MAX_BEAMS = 2000
MAX_SECTIONS = 256
MAX_CASES = 50
MAX_LOADS = 10000
MAX_STEPS = 100
MAX_NODE_STEPS = 50000

# Names are labels, never interpreted as commands. Case names are also used
# by the native workflow for a new directory inside each isolated solve.
Name = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=80,
        pattern=r'^[^<>:"/\\|?*\x00-\x1f\x7f]+$',
    ),
]
UnitSystem = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=120,
        pattern=r'^[^\x00-\x1f\x7f]+$',
    ),
]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Nonnegative = Annotated[FiniteFloat, Field(ge=0)]


class JsonModel(BaseModel):
    """Strict request and response values, rejecting unknown fields."""

    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class NodeInput(JsonModel):
    """A named node in model units."""

    name: Name
    coordinates: list[FiniteFloat] = Field(min_length=2, max_length=3)


class SectionInput(JsonModel):
    """Elastic beam-column properties; the additional fields are needed in 3D."""

    name: Name
    e_mod: Positive
    area: Positive
    inertia: Positive
    i_y: Positive | None = None
    g_mod: Positive | None = None
    j_mod: Positive | None = None
    weight_per_length: Nonnegative = 0.0


class BeamInput(JsonModel):
    """A two-node member referencing an elastic section by name."""

    name: Name
    start: Name
    end: Name
    section: Name


class SupportInput(JsonModel):
    """One boolean flag per DOF; True denotes a fixed DOF."""

    node: Name
    dofs: list[bool] = Field(min_length=3, max_length=6)


class NodalLoadInput(JsonModel):
    """Signed forces or moments, in OpenSees DOF order and model units."""

    node: Name
    values: list[FiniteFloat] = Field(min_length=3, max_length=6)


class CaseInput(JsonModel):
    """An independent static load case."""

    name: Name
    loads: list[NodalLoadInput] = Field(max_length=MAX_NODES)


def _unique(names: list[str], kind: str) -> set[str]:
    if len(set(names)) != len(names):
        msg = f'{kind} names must be unique.'
        raise ValueError(msg)
    return set(names)


def _reference(name: str, names: set[str], kind: str) -> None:
    if name not in names:
        msg = f'Unknown {kind}: {name!r}.'
        raise ValueError(msg)


def _size(values: Sequence[object], expected: int, description: str) -> None:
    if len(values) != expected:
        msg = f'{description} requires {expected} entries.'
        raise ValueError(msg)


class AnalyzeRequest(JsonModel):
    """A bounded named frame model and one static analysis request."""

    name: Name
    dimensionality: Literal['2D Frame', '3D Frame']
    units: UnitSystem
    nodes: list[NodeInput] = Field(min_length=2, max_length=MAX_NODES)
    sections: list[SectionInput] = Field(min_length=1, max_length=MAX_SECTIONS)
    beams: list[BeamInput] = Field(min_length=1, max_length=MAX_BEAMS)
    supports: list[SupportInput] = Field(min_length=1, max_length=MAX_NODES)
    cases: list[CaseInput] = Field(min_length=1, max_length=MAX_CASES)
    case_name: Name
    steps: int = Field(default=1, ge=1, le=MAX_STEPS)

    @model_validator(mode='after')
    def validate_model(self) -> Self:
        """Check references, DOFs, unique connectivity and bounded solve size.

        Raises:
            ValueError: Structurally invalid or inconsistent model input.
        """
        if len(self.nodes) * self.steps > MAX_NODE_STEPS:
            msg = f'Number of nodes times steps exceeds {MAX_NODE_STEPS}.'
            raise ValueError(msg)
        if sum(len(case.loads) for case in self.cases) > MAX_LOADS:
            msg = f'Model exceeds {MAX_LOADS} total nodal loads.'
            raise ValueError(msg)

        ndm = 2 if self.dimensionality == '2D Frame' else 3
        ndf = 3 if self.dimensionality == '2D Frame' else 6
        node_names = _unique([node.name for node in self.nodes], 'Node')
        section_names = _unique(
            [section.name for section in self.sections], 'Section'
        )
        _unique([beam.name for beam in self.beams], 'Beam')
        _unique([support.node for support in self.supports], 'Support node')
        case_names = _unique([case.name for case in self.cases], 'Load case')
        _reference(self.case_name, case_names, 'static load case')
        coordinates = {node.name: node.coordinates for node in self.nodes}
        for node in self.nodes:
            _size(node.coordinates, ndm, f'Node {node.name!r} coordinate vector')

        self._validate_sections()
        self._validate_beams(node_names, section_names, coordinates)
        for support in self.supports:
            _reference(support.node, node_names, 'support node')
            _size(support.dofs, ndf, f'Support at {support.node!r}')
        if not any(any(support.dofs) for support in self.supports):
            msg = 'At least one degree of freedom must be restrained.'
            raise ValueError(msg)
        for case in self.cases:
            if case.name in {'.', '..'} or case.name.endswith('.'):
                msg = f'Invalid load case name: {case.name!r}.'
                raise ValueError(msg)
            for load in case.loads:
                _reference(load.node, node_names, 'loaded node')
                _size(
                    load.values, ndf, f'Load on {load.node!r} in case {case.name!r}'
                )
        return self

    def _validate_sections(self) -> None:
        if self.dimensionality == '3D Frame':
            for section in self.sections:
                if any(
                    value is None
                    for value in (section.i_y, section.g_mod, section.j_mod)
                ):
                    msg = (
                        f'3D section {section.name!r} requires i_y, g_mod and j_mod.'
                    )
                    raise ValueError(msg)

    def _validate_beams(
        self,
        node_names: set[str],
        section_names: set[str],
        coordinates: dict[str, list[float]],
    ) -> None:
        connectivity: set[frozenset[str]] = set()
        for beam in self.beams:
            _reference(beam.start, node_names, 'beam start node')
            _reference(beam.end, node_names, 'beam end node')
            _reference(beam.section, section_names, 'beam section')
            length = math.dist(coordinates[beam.start], coordinates[beam.end])
            if beam.start == beam.end or not math.isfinite(length) or length <= 0.0:
                msg = f'Beam {beam.name!r} must have positive finite length.'
                raise ValueError(msg)
            pair = frozenset((beam.start, beam.end))
            if pair in connectivity:
                msg = f'Beam {beam.name!r} duplicates an existing member connection.'
                raise ValueError(msg)
            connectivity.add(pair)


class RenderNode(JsonModel):
    """Primary node geometry in model units."""

    name: str
    coordinates: list[FiniteFloat]


class RenderElement(JsonModel):
    """Native element type and ordered node connectivity."""

    name: str
    type: str
    nodes: list[str]


class RenderModel(JsonModel):
    """Geometry associated with the solved result."""

    nodes: list[RenderNode]
    elements: list[RenderElement]


class ResultStep(JsonModel):
    """Displacements and reactions from one converged analysis step."""

    label: str
    displacements: dict[str, list[FiniteFloat]]
    reactions: dict[str, list[FiniteFloat]]


class AnalyzeResponse(JsonModel):
    """Named model results; all numeric values use the declared model units."""

    case_name: str
    unit_system: str
    model: RenderModel
    steps: list[ResultStep] = Field(min_length=1, max_length=MAX_STEPS)
