"""Validated, JSON-only data exchange for the frame editing application."""

from __future__ import annotations

import hashlib
import json
import math
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    field_validator,
    model_validator,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_NODES = 1000
MAX_BEAMS = 2000
MAX_SECTIONS = 256
MAX_CASES = 50
MAX_COMBINATIONS = 100
MAX_LOADS = 10000
MAX_STEPS = 100
MAX_NODE_STEPS = 50000
MAX_MEMBER_STEPS = 50000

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


class MemberLoadInput(JsonModel):
    """Uniform beam load as signed global forces per unit member length."""

    member: Name
    coordinate_system: Literal['global']
    values: list[FiniteFloat] = Field(min_length=2, max_length=3)


class CaseInput(JsonModel):
    """An independent static load case."""

    name: Name
    loads: list[NodalLoadInput] = Field(default_factory=list, max_length=MAX_NODES)
    member_loads: list[MemberLoadInput] = Field(
        default_factory=list, max_length=MAX_BEAMS
    )


class CombinationInput(JsonModel):
    """Explicit user-defined signed factors referencing named static cases.

    This is a model definition, not an instruction to solve or combine
    cases, nor a code-specified load combination. Factors are finite and
    may be negative or individually zero; at least one must be nonzero.
    """

    name: Name
    factors: dict[Name, FiniteFloat] = Field(min_length=1, max_length=MAX_CASES)

    @field_validator('factors', mode='before')
    @classmethod
    def validate_factor_names(cls, value: object) -> object:
        """Reject distinctly spelled factor keys that normalize identically.

        Raises:
            ValueError: Two case keys differ only in surrounding whitespace.
        """
        if isinstance(value, dict):
            names = [name.strip() for name in value if isinstance(name, str)]
            if len(names) != len(set(names)):
                msg = 'Combination factor case names must be unique after normalization.'
                raise ValueError(msg)
        return value

    @model_validator(mode='after')
    def validate_definition(self) -> Self:
        """Reject empty-effect combinations and names unsuitable for labels.

        Raises:
            ValueError: Invalid name or all-zero factors.
        """
        if self.name in {'.', '..'} or self.name.endswith('.'):
            msg = f'Invalid combination name: {self.name!r}.'
            raise ValueError(msg)
        if not any(self.factors.values()):
            msg = f'Combination {self.name!r} requires at least one nonzero factor.'
            raise ValueError(msg)
        return self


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


class ModelInput(JsonModel):
    """A consistent model definition, possibly an incomplete draft.

    Contains geometry, sections, connectivity, supports, all named case
    definitions and optional user-defined combinations. Empty collections
    and unrestrained drafts are permitted. Every present definition and
    reference is validated. This does not execute an analysis or establish
    solve-readiness, structural stability or compliance.
    """

    name: Name
    dimensionality: Literal['2D Frame', '3D Frame']
    units: UnitSystem
    nodes: list[NodeInput] = Field(default_factory=list, max_length=MAX_NODES)
    sections: list[SectionInput] = Field(
        default_factory=list, max_length=MAX_SECTIONS
    )
    beams: list[BeamInput] = Field(default_factory=list, max_length=MAX_BEAMS)
    supports: list[SupportInput] = Field(default_factory=list, max_length=MAX_NODES)
    cases: list[CaseInput] = Field(default_factory=list, max_length=MAX_CASES)
    combinations: list[CombinationInput] = Field(
        default_factory=list, max_length=MAX_COMBINATIONS
    )

    @model_validator(mode='after')
    def validate_model(self) -> Self:
        """Check model references, DOFs, unique connectivity and input limits."""
        self._validate_size()
        ndm = 2 if self.dimensionality == '2D Frame' else 3
        ndf = 3 if self.dimensionality == '2D Frame' else 6
        node_names = _unique([node.name for node in self.nodes], 'Node')
        section_names = _unique(
            [section.name for section in self.sections], 'Section'
        )
        beam_names = _unique([beam.name for beam in self.beams], 'Beam')
        _unique([support.node for support in self.supports], 'Support node')
        case_names = _unique([case.name for case in self.cases], 'Load case')
        coordinates = {node.name: node.coordinates for node in self.nodes}
        for node in self.nodes:
            _size(node.coordinates, ndm, f'Node {node.name!r} coordinate vector')

        self._validate_sections()
        self._validate_beams(node_names, section_names, coordinates)
        self._validate_load_cases(node_names, beam_names, ndm, ndf)
        self._validate_combinations(case_names)
        return self

    def _validate_size(self) -> None:
        if (
            sum(len(case.loads) + len(case.member_loads) for case in self.cases)
            > MAX_LOADS
        ):
            msg = f'Model exceeds {MAX_LOADS} total nodal and member loads.'
            raise ValueError(msg)

    def _validate_load_cases(
        self, node_names: set[str], beam_names: set[str], ndm: int, ndf: int
    ) -> None:
        for support in self.supports:
            _reference(support.node, node_names, 'support node')
            _size(support.dofs, ndf, f'Support at {support.node!r}')
        for case in self.cases:
            if case.name in {'.', '..'} or case.name.endswith('.'):
                msg = f'Invalid load case name: {case.name!r}.'
                raise ValueError(msg)
            for load in case.loads:
                _reference(load.node, node_names, 'loaded node')
                _size(
                    load.values, ndf, f'Load on {load.node!r} in case {case.name!r}'
                )
            for member_load in case.member_loads:
                _reference(member_load.member, beam_names, 'loaded member')
                _size(
                    member_load.values,
                    ndm,
                    f'Uniform global load on {member_load.member!r} in case {case.name!r}',
                )

    def _validate_combinations(self, case_names: set[str]) -> None:
        _unique(
            [combination.name for combination in self.combinations], 'Combination'
        )
        for combination in self.combinations:
            for case_name in combination.factors:
                _reference(
                    case_name,
                    case_names,
                    f'load case referenced by combination {combination.name!r}',
                )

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


class AnalyzeRequest(ModelInput):
    """A single static execution request with minimum valid model definitions.

    Unlike a revisionable draft, a run requires the existing minimum
    geometry, sections, supports and load cases, and a restrained DOF.
    These checks still do not guarantee stability or convergence.
    """

    nodes: list[NodeInput] = Field(min_length=2, max_length=MAX_NODES)
    sections: list[SectionInput] = Field(min_length=1, max_length=MAX_SECTIONS)
    beams: list[BeamInput] = Field(min_length=1, max_length=MAX_BEAMS)
    supports: list[SupportInput] = Field(min_length=1, max_length=MAX_NODES)
    cases: list[CaseInput] = Field(min_length=1, max_length=MAX_CASES)
    case_name: Name
    steps: int = Field(default=1, ge=1, le=MAX_STEPS)

    @model_validator(mode='after')
    def validate_run(self) -> Self:
        """Check selected case and bounded execution size.

        Raises:
            ValueError: Missing restraint or too many node-steps or member-steps.
        """
        _reference(
            self.case_name, {case.name for case in self.cases}, 'static load case'
        )
        if not any(any(support.dofs) for support in self.supports):
            msg = 'At least one degree of freedom must be restrained.'
            raise ValueError(msg)
        if len(self.nodes) * self.steps > MAX_NODE_STEPS:
            msg = f'Number of nodes times steps exceeds {MAX_NODE_STEPS}.'
            raise ValueError(msg)
        if len(self.beams) * self.steps > MAX_MEMBER_STEPS:
            msg = f'Number of beams times steps exceeds {MAX_MEMBER_STEPS}.'
            raise ValueError(msg)
        return self


def canonical_analyze_input_json(request: AnalyzeRequest) -> str:
    """Serialize the entire validated request, preserving list order."""
    return json.dumps(
        request.model_dump(mode='json'),
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def analyze_input_sha256(request: AnalyzeRequest) -> str:
    """Hash the exact UTF-8 canonical validated input, for CLI and API."""
    return hashlib.sha256(
        canonical_analyze_input_json(request).encode('utf-8')
    ).hexdigest()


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


ForceComponent = Literal['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']


class MemberEndActions(JsonModel):
    """Local nodal-end resisting actions, not section-force diagram signs.

    The i and j ends match the start and end node order of the native
    element. Forces/moments are in the declared model units and follow
    native localForce axes (2D: Fx, Fy, Mz; 3D: Fx, Fy, Fz, Mx, My, Mz).
    """

    i: dict[ForceComponent, FiniteFloat]
    j: dict[ForceComponent, FiniteFloat]


class ResultStep(JsonModel):
    """Displacements and reactions from one converged analysis step."""

    label: str
    displacements: dict[str, list[FiniteFloat]]
    reactions: dict[str, list[FiniteFloat]]
    member_forces: dict[str, MemberEndActions] = Field(default_factory=dict)


class AnalysisProvenance(JsonModel):
    """Traceable analysis inputs, actual native solver settings and completion.

    input_sha256 fingerprints the complete validated request, including the
    selected case, units, loads, section properties and steps, with sorted
    JSON keys and preserved list order. topology_sha256 fingerprints native
    model geometry/connectivity only, not section properties. This metadata
    documents analysis execution, not design/code compliance.
    """

    schema_version: Literal[1] = 1
    run_id: str
    input_sha256: str
    topology_sha256: str
    solver_version: str
    analysis_type: Literal['Static'] = 'Static'
    status: Literal['succeeded'] = 'succeeded'
    unit_system: str
    started_utc: str
    finished_utc: str
    completed_steps: int
    final_load_factor: FiniteFloat
    analysis_settings: dict[str, object]


class AnalyzeResponse(JsonModel):
    """Named model results; all numeric values use the declared model units."""

    case_name: str
    unit_system: str
    model: RenderModel
    steps: list[ResultStep] = Field(min_length=1, max_length=MAX_STEPS)
    provenance: AnalysisProvenance | None = None
