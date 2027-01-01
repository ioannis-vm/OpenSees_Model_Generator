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
MAX_LOAD_PATTERNS = 50
MAX_COMBINATIONS = 100
MAX_LOADS = 10000
MAX_STEPS = 100
MAX_NODE_STEPS = 50000
MAX_MEMBER_STEPS = 50000
# Limit the number of scalar native continuum point responses per case.
MAX_POINT_VALUES = 1_200_000
MAX_MODES = 100
MAX_SPECTRUM_ORDINATES = 2000
MAX_MASS_ASSIGNMENTS = 10000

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
Poisson = Annotated[FiniteFloat, Field(gt=-1, lt=0.5)]
ModelDimension = Literal['2D Frame', '3D Frame', '3D Solid']


def model_dimensions(dimensionality: ModelDimension) -> tuple[int, int]:
    """Return coordinate and displacement vector lengths, respectively."""
    return (
        (2, 3)
        if dimensionality == '2D Frame'
        else (3, 6)
        if dimensionality == '3D Frame'
        else (3, 3)
    )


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
    """A two-node elastic member with a native OpenSees transformation.

    angle is the local-axis orientation in radians; only 3D frames allow
    nonzero angle. PDelta and Corotational are per-member options, not
    global nonlinear analysis settings or SAP-style analysis cases.
    """

    name: Name
    start: Name
    end: Name
    section: Name
    transf_type: Literal['Linear', 'PDelta', 'Corotational'] = 'Linear'
    angle: FiniteFloat = 0.0


class ShellSectionInput(JsonModel):
    """Elastic isotropic membrane-plate section with no implicit mass."""

    name: Name
    e_mod: Positive
    poisson: Poisson
    thickness: Positive


class ShellInput(JsonModel):
    """ShellMITC4 with a planar convex quadrilateral in boundary order."""

    name: Name
    nodes: list[Name] = Field(min_length=4, max_length=4)
    section: Name


class SolidMaterialInput(JsonModel):
    """Elastic isotropic three-dimensional material."""

    name: Name
    e_mod: Positive
    poisson: Poisson


class BrickInput(JsonModel):
    """stdBrick with four positively ordered lower and four upper corners."""

    name: Name
    nodes: list[Name] = Field(min_length=8, max_length=8)
    material: Name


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


class LoadPatternInput(JsonModel):
    """Reusable physical load assignments, without an implicit case or code factors."""

    name: Name
    loads: list[NodalLoadInput] = Field(default_factory=list, max_length=MAX_NODES)
    member_loads: list[MemberLoadInput] = Field(
        default_factory=list, max_length=MAX_BEAMS
    )


class CaseInput(JsonModel):
    """Independent static load case applying named patterns simultaneously.

    Legacy inline assignments remain supported but cannot be mixed with
    pattern factors. An empty mapping represents an inline or unloaded case.
    Signed and zero factors are valid; no automatic weight or code factors.
    """

    name: Name
    loads: list[NodalLoadInput] = Field(default_factory=list, max_length=MAX_NODES)
    member_loads: list[MemberLoadInput] = Field(
        default_factory=list, max_length=MAX_BEAMS
    )

    pattern_factors: dict[Name, FiniteFloat] = Field(
        default_factory=dict, max_length=MAX_LOAD_PATTERNS
    )

    @field_validator('pattern_factors', mode='before')
    @classmethod
    def validate_pattern_factor_names(cls, value: object) -> object:
        """Reject separate keys which normalize to the same pattern.

        Raises:
            ValueError: Pattern keys collide after whitespace normalization.
        """
        if isinstance(value, dict):
            names = [name.strip() for name in value if isinstance(name, str)]
            if len(names) != len(set(names)):
                msg = 'Load pattern factor names must be unique after normalization.'
                raise ValueError(msg)
        return value

    @model_validator(mode='after')
    def validate_load_source(self) -> Self:
        """Reject ambiguous mixing of inline and reusable assignments.

        Raises:
            ValueError: Both assignment modes have nonempty data.
        """
        if self.pattern_factors and (self.loads or self.member_loads):
            msg = f'Case {self.name!r} cannot mix inline loads and load pattern factors.'
            raise ValueError(msg)
        return self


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


def _sum_load(
    totals: dict[str, list[float]],
    target: str,
    values: list[float],
    factor: float,
    case_name: str,
) -> None:
    previous = totals.get(target, [0.0] * len(values))
    result = [
        old + value * factor for old, value in zip(previous, values, strict=True)
    ]
    if not all(math.isfinite(value) for value in result):
        msg = f'Nonfinite effective load at {target!r} in case {case_name!r}.'
        raise ValueError(msg)
    totals[target] = result


class NodalMassInput(JsonModel):
    """Explicit diagonal nodal mass, in model-consistent translational/rotary units."""

    node: Name
    values: list[Nonnegative] = Field(min_length=3, max_length=6)


class MassSourceInput(JsonModel):
    """Named nodal mass assignments; no implicit gravity conversion."""

    name: Name
    masses: list[NodalMassInput] = Field(default_factory=list, max_length=MAX_NODES)


class ModalCaseInput(JsonModel):
    """Named unstressed linear eigenvalue case."""

    name: Name
    mass_source: Name
    num_modes: int = Field(ge=1, le=MAX_MODES)


class ResponseSpectrumCaseInput(JsonModel):
    """Explicit pseudo-spectral accelerations in model length/time squared."""

    name: Name
    modal_case: Name
    excitation_dof: int = Field(ge=1, le=3)
    periods: list[Nonnegative] = Field(
        min_length=2, max_length=MAX_SPECTRUM_ORDINATES
    )
    accelerations: list[Nonnegative] = Field(
        min_length=2, max_length=MAX_SPECTRUM_ORDINATES
    )

    @model_validator(mode='after')
    def validate_ordinates(self) -> Self:
        """Require equal-length increasing period and acceleration vectors.

        Raises:
            ValueError: The spectrum ordinates are inconsistent.
        """
        if len(self.periods) != len(self.accelerations):
            msg = 'Spectrum periods and accelerations must have equal lengths.'
            raise ValueError(msg)
        if any(b <= a for a, b in zip(self.periods, self.periods[1:], strict=False)):
            msg = 'Spectrum periods must be strictly increasing.'
            raise ValueError(msg)
        return self


class SequenceStageInput(JsonModel):
    """A signed proportional addition of one named static load case."""

    case_name: Name
    load_scale: FiniteFloat = 1.0

    @field_validator('load_scale')
    @classmethod
    def validate_scale(cls, value: float) -> float:
        """Reject a zero addition; use a nonzero signed physical multiplier.

        Raises:
            ValueError: The multiplier is zero.
        """
        if value == 0:
            msg = 'Sequence stage load scale must be nonzero.'
            raise ValueError(msg)
        return value


class SequenceCaseInput(JsonModel):
    """Ordered physical loading history; execution step sizes are separate."""

    name: Name
    stages: list[SequenceStageInput] = Field(min_length=1, max_length=MAX_CASES)


class ReferenceLineInput(JsonModel):
    """Named construction datum in declared model length units."""

    name: Name
    coordinate: FiniteFloat


class ReferenceGridInput(JsonModel):
    """Ordered, nonuniform reference ordinates on one global axis."""

    axis: Literal['X', 'Y', 'Z']
    lines: list[ReferenceLineInput] = Field(min_length=1, max_length=250)

    @model_validator(mode='after')
    def validate_lines(self) -> Self:
        """Ensure unique labels and strictly increasing ordinates.

        Raises:
            ValueError: Invalid grid geometry or labels.
        """
        _unique([line.name for line in self.lines], 'Grid line')
        for a, b in zip(self.lines, self.lines[1:], strict=False):
            if (
                not math.isfinite(b.coordinate - a.coordinate)
                or a.coordinate >= b.coordinate
            ):
                msg = 'Reference grid coordinates must increase strictly with finite spans.'
                raise ValueError(msg)
        return self


class ModelInput(JsonModel):
    """A consistent model definition, possibly an incomplete draft.

    Contains geometry, sections, connectivity, supports, all named case
    definitions, reusable load patterns and optional user-defined combinations. Empty collections
    and unrestrained drafts are permitted. Every present definition and
    reference is validated. This does not execute an analysis or establish
    solve-readiness, structural stability or compliance.
    """

    name: Name
    dimensionality: ModelDimension
    units: UnitSystem
    reference_grids: list[ReferenceGridInput] = Field(
        default_factory=list, max_length=3
    )
    nodes: list[NodeInput] = Field(default_factory=list, max_length=MAX_NODES)
    sections: list[SectionInput] = Field(
        default_factory=list, max_length=MAX_SECTIONS
    )
    beams: list[BeamInput] = Field(default_factory=list, max_length=MAX_BEAMS)
    shell_sections: list[ShellSectionInput] = Field(
        default_factory=list, max_length=MAX_SECTIONS
    )
    shells: list[ShellInput] = Field(default_factory=list, max_length=MAX_BEAMS)
    solid_materials: list[SolidMaterialInput] = Field(
        default_factory=list, max_length=MAX_SECTIONS
    )
    bricks: list[BrickInput] = Field(default_factory=list, max_length=MAX_BEAMS)
    supports: list[SupportInput] = Field(default_factory=list, max_length=MAX_NODES)
    load_patterns: list[LoadPatternInput] = Field(
        default_factory=list, max_length=MAX_LOAD_PATTERNS
    )
    cases: list[CaseInput] = Field(default_factory=list, max_length=MAX_CASES)
    combinations: list[CombinationInput] = Field(
        default_factory=list, max_length=MAX_COMBINATIONS
    )

    sequence_cases: list[SequenceCaseInput] = Field(
        default_factory=list, max_length=MAX_CASES
    )
    mass_sources: list[MassSourceInput] = Field(
        default_factory=list, max_length=MAX_CASES
    )
    modal_cases: list[ModalCaseInput] = Field(
        default_factory=list, max_length=MAX_CASES
    )
    response_spectrum_cases: list[ResponseSpectrumCaseInput] = Field(
        default_factory=list, max_length=MAX_CASES
    )

    @model_validator(mode='after')
    def validate_model(self) -> Self:
        """Check model references, DOFs, unique connectivity and input limits.

        Raises:
            ValueError: Invalid reference grid axis.
        """
        self._validate_size()
        _unique([grid.axis for grid in self.reference_grids], 'Reference grid axis')
        if self.dimensionality == '2D Frame' and any(
            grid.axis == 'Y' for grid in self.reference_grids
        ):
            msg = '2D models support only X and Z reference grids.'
            raise ValueError(msg)
        ndm, ndf = model_dimensions(self.dimensionality)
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
        self._validate_native_elements(node_names, coordinates)
        self._validate_load_cases(node_names, beam_names, ndm, ndf)
        self._validate_combinations(case_names)
        self._validate_dynamic_cases(node_names, case_names, ndm, ndf)
        return self

    def _validate_native_elements(
        self, node_names: set[str], coordinates: dict[str, list[float]]
    ) -> None:
        from osmg.app.element_geometry import (  # noqa: PLC0415
            validate_brick,
            validate_shell,
        )

        if self.dimensionality != '3D Frame' and (
            self.shells or self.shell_sections
        ):
            msg = 'Shells and shell sections require a 3D Frame model.'
            raise ValueError(msg)
        if self.dimensionality != '3D Solid' and (
            self.bricks or self.solid_materials
        ):
            msg = 'Bricks and solid materials require a 3D Solid model.'
            raise ValueError(msg)
        if self.dimensionality == '3D Solid' and (self.beams or self.sections):
            msg = '3D Solid models cannot contain frame beams or sections.'
            raise ValueError(msg)
        _unique(
            [item.name for item in [*self.beams, *self.shells, *self.bricks]],
            'Element',
        )
        shell_sections = _unique(
            [section.name for section in self.shell_sections], 'Shell section'
        )
        solid_materials = _unique(
            [material.name for material in self.solid_materials], 'Solid material'
        )
        connectivity: set[frozenset[str]] = set()
        for element in [*self.shells, *self.bricks]:
            _unique(element.nodes, f'Node in {element.name!r}')
            for name in element.nodes:
                _reference(name, node_names, 'native element node')
            connected = frozenset(element.nodes)
            if connected in connectivity:
                msg = f'Element {element.name!r} duplicates an existing native element connection.'
                raise ValueError(msg)
            connectivity.add(connected)
            points = [coordinates[name] for name in element.nodes]
            if isinstance(element, ShellInput):
                _reference(element.section, shell_sections, 'shell section')
                validate_shell(points)
            else:
                _reference(element.material, solid_materials, 'solid material')
                validate_brick(points)

    def _validate_size(self) -> None:
        if len(self.beams) + len(self.shells) + len(self.bricks) > MAX_BEAMS:
            msg = f'Model exceeds {MAX_BEAMS} elements.'
            raise ValueError(msg)
        if (
            sum(
                len(group.loads) + len(group.member_loads)
                for group in [*self.load_patterns, *self.cases]
            )
            > MAX_LOADS
        ):
            msg = f'Model exceeds {MAX_LOADS} stored nodal and member loads.'
            raise ValueError(msg)

    def _validate_load_cases(
        self, node_names: set[str], beam_names: set[str], ndm: int, ndf: int
    ) -> None:
        for support in self.supports:
            _reference(support.node, node_names, 'support node')
            _size(support.dofs, ndf, f'Support at {support.node!r}')
        pattern_names = _unique(
            [pattern.name for pattern in self.load_patterns], 'Load pattern'
        )
        for group in [*self.load_patterns, *self.cases]:
            if group.name in {'.', '..'} or group.name.endswith('.'):
                msg = f'Invalid load pattern or case name: {group.name!r}.'
                raise ValueError(msg)
            for load in group.loads:
                _reference(load.node, node_names, 'loaded node')
                _size(load.values, ndf, f'Load on {load.node!r} in {group.name!r}')
            for member_load in group.member_loads:
                _reference(member_load.member, beam_names, 'loaded member')
                _size(
                    member_load.values,
                    ndm,
                    f'Uniform global load on {member_load.member!r} in {group.name!r}',
                )
        for case in self.cases:
            for pattern_name in case.pattern_factors:
                _reference(
                    pattern_name,
                    pattern_names,
                    f'load pattern in case {case.name!r}',
                )
            # Check all cases during model validation, not just the selected run.
            self.resolved_case_loads(case)

    def resolved_case_loads(
        self, case: CaseInput
    ) -> tuple[dict[str, list[float]], dict[str, list[float]]]:
        """Return effective nodal/global uniform vectors for one static case.

        Multiply the specified reusable patterns by their explicit signed
        factors, then sum duplicate assignments by exact target name. The
        factor mapping is visited in sorted order to make arithmetic
        deterministic under canonical JSON key reordering. Inline loads
        retain their original additive sequence. All calculations are finite.

        Raises:
            ValueError: Mixed sources, unknown patterns or nonfinite effective loads.
        """
        if case.pattern_factors and (case.loads or case.member_loads):
            msg = f'Case {case.name!r} cannot mix inline loads and pattern factors.'
            raise ValueError(msg)
        patterns = {pattern.name: pattern for pattern in self.load_patterns}
        sources: list[tuple[CaseInput | LoadPatternInput, float]] = [(case, 1.0)]
        if case.pattern_factors:
            sources = []
            for name, factor in sorted(case.pattern_factors.items()):
                _reference(
                    name, set(patterns), f'load pattern in case {case.name!r}'
                )
                sources.append((patterns[name], factor))
        nodal: dict[str, list[float]] = {}
        member: dict[str, list[float]] = {}
        for source, factor in sources:
            for load in source.loads:
                _sum_load(nodal, load.node, load.values, factor, case.name)
            for load in source.member_loads:
                _sum_load(member, load.member, load.values, factor, case.name)
        return nodal, member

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

    def _validate_dynamic_cases(
        self, node_names: set[str], case_names: set[str], ndm: int, ndf: int
    ) -> None:
        source_names = _unique(
            [source.name for source in self.mass_sources], 'Mass source'
        )
        modal_names = _unique([case.name for case in self.modal_cases], 'Modal case')
        spectrum_names = _unique(
            [case.name for case in self.response_spectrum_cases],
            'Response spectrum case',
        )
        sequence_names = _unique(
            [case.name for case in self.sequence_cases], 'Sequence case'
        )
        _unique(
            [*case_names, *modal_names, *spectrum_names, *sequence_names],
            'Analysis case',
        )
        for sequence in self.sequence_cases:
            stage_names = _unique(
                [stage.case_name for stage in sequence.stages],
                f'Static stage in {sequence.name!r}',
            )
            for stage_name in stage_names:
                _reference(stage_name, case_names, 'sequence static case')
        if (
            sum(len(source.masses) for source in self.mass_sources)
            > MAX_MASS_ASSIGNMENTS
        ):
            msg = f'Model exceeds {MAX_MASS_ASSIGNMENTS} nodal mass assignments.'
            raise ValueError(msg)
        for source in self.mass_sources:
            _unique(
                [mass.node for mass in source.masses],
                f'Mass node in {source.name!r}',
            )
            for mass in source.masses:
                _reference(mass.node, node_names, 'mass node')
                _size(mass.values, ndf, f'Mass at {mass.node!r} in {source.name!r}')
        for case in self.modal_cases:
            _reference(case.mass_source, source_names, 'modal mass source')
        for case in self.response_spectrum_cases:
            _reference(case.modal_case, modal_names, 'response spectrum modal case')
            if case.excitation_dof > ndm:
                msg = 'Spectrum excitation DOF must be translational in the model dimensionality.'
                raise ValueError(msg)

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
            if self.dimensionality == '2D Frame' and beam.angle != 0.0:
                msg = f'Beam {beam.name!r} angle about its local axis is only supported in 3D.'
                raise ValueError(msg)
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
        self._validate_linear_udl()

    def _validate_linear_udl(self) -> None:
        nonlinear = {
            beam.name for beam in self.beams if beam.transf_type != 'Linear'
        }
        if not nonlinear:
            return
        # Named load patterns and direct cases share the member_loads field.
        # Older documents may have only direct cases.
        for group in (*self.cases, *getattr(self, 'load_patterns', ())):
            for load in group.member_loads:
                if load.member in nonlinear:
                    msg = (
                        f'Uniform member loads require Linear transformation: '
                        f'member {load.member!r}.'
                    )
                    raise ValueError(msg)


class AnalyzeRequest(ModelInput):
    """A single static execution request with minimum valid model definitions.

    Unlike a revisionable draft, a run requires the existing minimum
    geometry, sections, supports and load cases, and a restrained DOF.
    These checks still do not guarantee stability or convergence.
    """

    nodes: list[NodeInput] = Field(min_length=2, max_length=MAX_NODES)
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
        if not (self.beams or self.shells or self.bricks):
            msg = 'At least one supported element is required.'
            raise ValueError(msg)
        if (
            len(self.beams) + len(self.shells) + len(self.bricks)
        ) * self.steps > MAX_MEMBER_STEPS:
            msg = f'Number of elements times steps exceeds {MAX_MEMBER_STEPS}.'
            raise ValueError(msg)
        point_values = (64 * len(self.shells) + 96 * len(self.bricks)) * self.steps
        if point_values > MAX_POINT_VALUES:
            msg = f'Number of continuum integration-point values exceeds {MAX_POINT_VALUES}.'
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


class ShellPointResponse(JsonModel):
    """Native ShellMITC4 local section resultants and generalized deformations.

    One-based Gauss point; ordered resultants N11, N22, N12, M11, M22,
    M12, Q13, Q23 and deformations epsilon11, epsilon22, gamma12,
    kappa11, kappa22, 2*kappa12, gamma13, gamma23. Native signs.
    """

    point: int = Field(ge=1, le=4)
    resultants: list[FiniteFloat] = Field(min_length=8, max_length=8)
    deformations: list[FiniteFloat] = Field(min_length=8, max_length=8)


class BrickPointResponse(JsonModel):
    """Native stdBrick global stress and engineering strain at a Gauss point.

    One-based integration point; ordered components xx, yy, zz, xy, yz, xz.
    Shear strains are engineering gamma components, not tensor shear strains.
    """

    point: int = Field(ge=1, le=8)
    stresses: list[FiniteFloat] = Field(min_length=6, max_length=6)
    strains: list[FiniteFloat] = Field(min_length=6, max_length=6)


class ResultStep(JsonModel):
    """Displacements and reactions from one converged analysis step."""

    label: str
    displacements: dict[str, list[FiniteFloat]]
    reactions: dict[str, list[FiniteFloat]]
    member_forces: dict[str, MemberEndActions] = Field(default_factory=dict)
    # Global native resisting nodal actions, keyed by element and node names.
    # Six force/moment components per shell node, three force components per brick node.
    element_nodal_actions: dict[str, dict[str, list[FiniteFloat]]] = Field(
        default_factory=dict
    )
    shell_point_responses: dict[str, list[ShellPointResponse]] = Field(
        default_factory=dict
    )
    brick_point_responses: dict[str, list[BrickPointResponse]] = Field(
        default_factory=dict
    )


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
