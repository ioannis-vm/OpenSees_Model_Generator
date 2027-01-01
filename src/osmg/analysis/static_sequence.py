"""Bounded sequential static continuation on one native OpenSees domain.

Every stage adds an explicitly named load case to the previously committed
state. Previous load patterns are frozen at full stage factor, not discarded.
This is neither an independent-case batch nor a linear analysis about a frozen
tangent. OpenSees domains are process-global; use separate processes for
concurrent native analyses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from threading import Lock
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from osmg.analysis.load_case import StaticLoadCase
from osmg.analysis.solver import Analysis, AnalysisSettings, ops
from osmg.core.common import NDF, NDM, THREE_DIMENSIONAL
from osmg.core.osmg_collections import BeamColumnAssembly
from osmg.model_objects.element import ElasticBeamColumn
from osmg.model_objects.section import ElasticSection

if TYPE_CHECKING:
    from collections.abc import Iterable

    from osmg.analysis.load_case import LoadCaseRegistry
    from osmg.core.model import Model
    from osmg.model_objects.element import Element
    from osmg.model_objects.node import Node

_SEQUENCE_LOCK = Lock()
_BEAM_NODES = 2
_COMPONENTS = {
    '2D Frame': ('Fx', 'Fy', 'Mz'),
    '3D Frame': ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'),
}


@dataclass(frozen=True)
class StaticStage:
    """A named static case to add proportionally over explicit load steps.

    load_scale is a signed multiplier of that case's reference loads; the
    stage's native pattern factor itself progresses from zero to one.
    """

    case_name: str
    steps: int = 1
    load_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate explicit stage parameters.

        Raises:
            ValueError: Invalid stage name, steps or load scale.
        """
        if not isinstance(self.case_name, str) or not self.case_name.strip():
            msg = 'A static stage requires a nonempty case name.'
            raise ValueError(msg)
        if type(self.steps) is not int or self.steps < 1:
            msg = 'Static stage steps must be a positive integer.'
            raise ValueError(msg)
        if (
            not isinstance(self.load_scale, Real)
            or isinstance(self.load_scale, bool)
            or not math.isfinite(self.load_scale)
        ):
            msg = 'Static stage load scale must be a finite signed number.'
            raise ValueError(msg)


@dataclass
class StaticStageResult:
    """Validated converged samples of total, not incremental, native responses.

    Load-factor indices refer to this stage's own pattern, not cumulative
    pseudo-time. held_cases identifies earlier frozen patterns. Native member
    end actions use local resisting-force signs, not section-cut signs.
    """

    stage: StaticStage
    pattern_tag: int
    held_cases: tuple[str, ...]
    status: Literal['not_run', 'running', 'succeeded', 'failed'] = 'not_run'
    error: str | None = None
    displacements: pd.DataFrame = field(default_factory=pd.DataFrame)
    reactions: pd.DataFrame = field(default_factory=pd.DataFrame)
    member_end_actions: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def completed_steps(self) -> int:
        """Number of converged steps with complete validated result samples."""
        return len(self.displacements)


@dataclass
class StaticSequenceResult:
    """Ordered stages and their converged result samples."""

    stages: dict[str, StaticStageResult]
    model_name: str
    dimensionality: str
    solver_version: str
    analysis_settings: dict[str, object]

    @property
    def succeeded(self) -> bool:
        """Whether all requested stages completed and were fully recorded."""
        return all(stage.status == 'succeeded' for stage in self.stages.values())

    @property
    def final_stage(self) -> StaticStageResult:
        """Return the last stage, but only for a fully successful sequence.

        Raises:
            RuntimeError: The sequence is incomplete or failed.
        """
        if not self.succeeded:
            msg = 'No complete final stage: static sequence failed or is incomplete.'
            raise RuntimeError(msg)
        return next(reversed(self.stages.values()))


class StaticSequenceError(RuntimeError):
    """A failed sequence; preceding converged results remain inspectable."""

    def __init__(
        self, failed_stage: str, results: StaticSequenceResult, detail: str
    ) -> None:
        """Capture failed stage and partial result, without retaining the domain."""
        super().__init__(f'Static stage {failed_stage!r} failed: {detail}')
        self.failed_stage = failed_stage
        self.results = results


def _validate_settings(settings: AnalysisSettings | None) -> AnalysisSettings:
    if settings is not None:
        if not isinstance(settings, AnalysisSettings):
            msg = 'Sequence settings must be an AnalysisSettings object.'
            raise TypeError(msg)
        if settings.ignore_by_tag or settings.restrict_dof is not None:
            msg = 'Sequential static analysis does not support ignored components or restricted DOF settings.'
            raise ValueError(msg)
        if (
            settings.constraints != ('Transformation',)
            or settings.numberer != 'RCM'
            or settings.system != 'Umfpack'
            or settings.solver != 'UmfPack'
        ):
            msg = 'Sequential static analysis currently uses fixed Transformation/RCM/Umfpack settings.'
            raise ValueError(msg)
        if settings.result_directory is not None:
            msg = 'Sequential static results are returned in memory; result_directory is not supported.'
            raise ValueError(msg)
    return AnalysisSettings(disable_default_recorders=True)


def _validate_element(
    element: Element,
    nodes: dict[int, Node],
    dimension: int,
) -> None:
    if (
        not isinstance(element, ElasticBeamColumn)
        or not isinstance(element.section, ElasticSection)
        or element.modified_stiffness_config is not None
        or element.visibility.skip_opensees_definition
    ):
        msg = 'Sequence results currently support active standard elastic beam-column elements only.'
        raise ValueError(msg)
    if (
        len(element.nodes) != _BEAM_NODES
        or any(nodes.get(node.uid) is not node for node in element.nodes)
        or not math.isfinite(element.clear_length())
        or element.clear_length() <= 0
    ):
        msg = (
            f'Invalid or unregistered member connectivity for element {element.uid}.'
        )
        raise ValueError(msg)
    if element.geomtransf.transf_type not in {'Linear', 'PDelta', 'Corotational'}:
        msg = f'Unsupported geometric transformation for element {element.uid}.'
        raise ValueError(msg)
    if any(
        np.any(offset)
        for offset in (element.geomtransf.offset_i, element.geomtransf.offset_j)
    ):
        msg = 'Sequential static analysis currently requires zero member offsets.'
        raise ValueError(msg)
    section = element.section
    properties = [section.e_mod, section.area, section.i_x]
    if dimension == THREE_DIMENSIONAL:
        properties.extend([section.i_y, section.g_mod, section.j_mod])
    if not all(math.isfinite(value) and value > 0 for value in properties):
        msg = f'Invalid elastic section properties for element {element.uid}.'
        raise ValueError(msg)


def _validate_model(model: Model) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if model.dimensionality not in _COMPONENTS:
        msg = 'Sequential static analysis currently requires a 2D or 3D frame.'
        raise ValueError(msg)
    nodes = model.get_all_nodes()
    dimension = NDM[model.dimensionality]
    for node in nodes.values():
        _finite_vector(
            node.coordinates, dimension, f'Coordinates at node {node.uid}'
        )
    elements = []
    for assembly in model.components.values():
        for element in assembly.elements.values():
            _validate_element(element, nodes, dimension)
            elements.append(element.uid)
    if not nodes or not elements or len(set(elements)) != len(elements):
        msg = (
            'A sequence requires nonempty geometry and distinct active element tags.'
        )
        raise ValueError(msg)
    return tuple(nodes), tuple(elements)


def _finite_vector(values: Iterable[float], size: int, description: str) -> None:
    vector = tuple(values)
    if len(vector) != size or any(
        not isinstance(value, Real)
        or isinstance(value, bool)
        or not math.isfinite(value)
        for value in vector
    ):
        msg = f'{description} must contain {size} finite numeric values.'
        raise ValueError(msg)


def _validate_supports(
    case: StaticLoadCase, first: StaticLoadCase, node_ids: set[int], ndf: int
) -> None:
    if case.elastic_supports or case.rigid_diaphragm:
        msg = (
            'Sequential static results currently support fixed supports only, '
            'no elastic supports or diaphragms.'
        )
        raise ValueError(msg)
    if (
        case.fixed_supports != first.fixed_supports
        or case.elastic_supports != first.elastic_supports
        or case.rigid_diaphragm != first.rigid_diaphragm
    ):
        msg = 'All sequential stages must use identical supports and constraints.'
        raise ValueError(msg)
    for uid, flags in case.fixed_supports.items():
        if (
            uid not in node_ids
            or len(flags) != ndf
            or not all(type(v) is bool for v in flags)
        ):
            msg = f'Invalid fixed support at node {uid}.'
            raise ValueError(msg)
    if not any(any(flags) for flags in case.fixed_supports.values()):
        msg = 'At least one fixed degree of freedom is required.'
        raise ValueError(msg)


def _validate_loads(
    case: StaticLoadCase,
    model: Model,
    node_ids: set[int],
    scale: float,
) -> None:
    ndf = NDF[model.dimensionality]
    dimension = NDM[model.dimensionality]
    for uid, values in case.load_registry.nodal_loads.items():
        if uid not in node_ids:
            msg = f'Nodal load refers to an unknown node: {uid}.'
            raise ValueError(msg)
        _finite_vector(values, ndf, f'Nodal load at node {uid}')
        _finite_vector(
            (float(value) * float(scale) for value in values),
            ndf,
            f'Scaled nodal load at node {uid}',
        )
    for uid, values in case.load_registry.component_udl.items():
        assembly = model.components.get(uid)
        if not isinstance(assembly, BeamColumnAssembly) or not assembly.elements:
            msg = f'Uniform load refers to a missing or incompatible beam assembly: {uid}.'
            raise TypeError(msg)
        _finite_vector(values, dimension, f'Uniform member load on assembly {uid}')
        _finite_vector(
            (float(value) * float(scale) for value in values),
            dimension,
            f'Scaled uniform member load on assembly {uid}',
        )
        if any(
            element.geomtransf.transf_type != 'Linear'
            for element in assembly.elements.values()
        ):
            msg = 'Uniform member loads require Linear transformation.'
            raise ValueError(msg)


def _validate_case(
    case: StaticLoadCase,
    model: Model,
    first: StaticLoadCase,
    node_ids: set[int],
    scale: float,
) -> None:
    if not isinstance(case, StaticLoadCase) or case.model is not model:
        msg = 'Every static stage must reference the identical registry model.'
        raise ValueError(msg)
    _validate_supports(case, first, node_ids, NDF[model.dimensionality])
    _validate_loads(case, model, node_ids, scale)


def _cases(
    registry: LoadCaseRegistry,
    stages: tuple[StaticStage, ...],
    node_ids: tuple[int, ...],
) -> tuple[StaticLoadCase, ...]:
    if not stages or not all(isinstance(stage, StaticStage) for stage in stages):
        msg = 'Supply at least one explicit StaticStage.'
        raise ValueError(msg)
    names = [stage.case_name for stage in stages]
    if len(set(names)) != len(names):
        msg = 'Sequential stage case names must be distinct.'
        raise ValueError(msg)
    if not set(names) <= set(registry.static):
        msg = 'Sequential stages must reference existing named static cases.'
        raise ValueError(msg)
    cases = tuple(registry.static[name] for name in names)
    for stage, case in zip(stages, cases, strict=True):
        _validate_case(
            case, registry.model, cases[0], set(node_ids), stage.load_scale
        )
    return cases


def _configure_analysis(steps: int) -> None:
    ops.system('Umfpack')
    ops.numberer('RCM')
    ops.constraints('Transformation')
    ops.test('EnergyIncr', 1.0e-8, 20, 0)
    ops.algorithm('KrylovNewton')
    ops.integrator('LoadControl', 1.0 / steps)
    ops.analysis('Static')


def _native_vector(values: object, size: int, description: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        msg = f'Incomplete or nonfinite native response: {description}.'
        raise RuntimeError(msg)
    return result


def _node_samples(ids: tuple[int, ...], ndf: int) -> tuple[np.ndarray, np.ndarray]:
    ops.reactions()
    displacements = np.concatenate(
        [
            _native_vector(ops.nodeDisp(uid), ndf, f'node {uid} displacement')
            for uid in ids
        ]
    )
    reactions = np.concatenate(
        [
            _native_vector(ops.nodeReaction(uid), ndf, f'node {uid} reaction')
            for uid in ids
        ]
    )
    return displacements, reactions


def _member_samples(ids: tuple[int, ...], num_components: int) -> np.ndarray:
    return np.concatenate(
        [
            _native_vector(
                ops.eleResponse(uid, 'localForce'),
                2 * num_components,
                f'element {uid} localForce',
            )
            for uid in ids
        ]
    )


def _run_stage(
    result: StaticStageResult,
    model: Model,
    node_ids: tuple[int, ...],
    element_ids: tuple[int, ...],
) -> None:
    ndf = NDF[model.dimensionality]
    components = _COMPONENTS[model.dimensionality]
    node_columns = pd.MultiIndex.from_product(
        [node_ids, range(1, ndf + 1)], names=('node', 'dof')
    )
    element_columns = pd.MultiIndex.from_product(
        [element_ids, ('i', 'j'), components], names=('element', 'end', 'component')
    )
    factor_history = []
    displacement_history = []
    reaction_history = []
    member_history = []
    try:
        for step in range(1, result.stage.steps + 1):
            code = ops.analyze(1)
            if code != 0:
                msg = f'Native step {step} did not converge (OpenSees return code {code}).'
                raise RuntimeError(msg)
            factor = float(ops.getLoadFactor(result.pattern_tag))
            if not math.isclose(
                factor, step / result.stage.steps, rel_tol=1e-8, abs_tol=1e-10
            ) or not all(
                math.isclose(float(ops.getLoadFactor(tag)), 1.0, rel_tol=1e-8)
                for tag in range(1, result.pattern_tag)
            ):
                msg = 'Native load factors do not match the active and held stage patterns.'
                raise RuntimeError(msg)
            displacements, reactions = _node_samples(node_ids, ndf)
            member_actions = _member_samples(element_ids, len(components))
            # Append only when all three total responses are complete.
            factor_history.append(factor)
            displacement_history.append(displacements)
            reaction_history.append(reactions)
            member_history.append(member_actions)
    finally:
        index = pd.Index(factor_history, name='stage_load_factor', dtype=float)
        result.displacements = pd.DataFrame(
            displacement_history, index=index, columns=node_columns
        )
        result.reactions = pd.DataFrame(
            reaction_history, index=index, columns=node_columns
        )
        result.member_end_actions = pd.DataFrame(
            member_history, index=index, columns=element_columns
        )


def run_static_sequence(
    registry: LoadCaseRegistry,
    stages: Iterable[StaticStage],
    *,
    settings: AnalysisSettings | None = None,
) -> StaticSequenceResult:
    """Apply distinct named static cases as sequential retained native loads.

    Uses standard elastic 2D/3D frame members (Linear, PDelta, Corotational),
    identical model and fixed supports throughout, no hidden spring supports
    or diaphragms or rigid member offsets, and named nodal or supported Linear UDL loads.
    Geometric transformation remains active throughout; no frozen tangent
    is constructed. Previous stages' loads are held at their converged full
    factors. All results are total responses, returned in memory, and the
    native domain is wiped even on failure.

    The function owns one previously empty native domain. Do not call while
    another analysis (including another thread) is using OpenSees.

    A domain setup, continuation, convergence or result extraction failure
    raises StaticSequenceError with partial stage results.

    Raises:
        RuntimeError: Another sequence is using this process.
    """
    configurations = tuple(stages)
    native_settings = _validate_settings(settings)
    model = registry.model
    node_ids, element_ids = _validate_model(model)
    cases = _cases(registry, configurations, node_ids)
    if not _SEQUENCE_LOCK.acquire(blocking=False):
        msg = 'Another sequential static analysis is using this OpenSees process.'
        raise RuntimeError(msg)
    try:
        return _execute_sequence(
            model, configurations, cases, native_settings, node_ids, element_ids
        )
    finally:
        _SEQUENCE_LOCK.release()


def _execute_sequence(
    model: Model,
    configurations: tuple[StaticStage, ...],
    cases: tuple[StaticLoadCase, ...],
    native_settings: AnalysisSettings,
    node_ids: tuple[int, ...],
    element_ids: tuple[int, ...],
) -> StaticSequenceResult:
    if ops.getNodeTags() or ops.getEleTags():
        msg = 'Sequential static analysis requires an empty OpenSees domain.'
        raise RuntimeError(msg)
    outcomes = StaticSequenceResult(
        stages={
            stage.case_name: StaticStageResult(
                stage,
                index + 1,
                tuple(earlier.case_name for earlier in configurations[:index]),
            )
            for index, stage in enumerate(configurations)
        },
        model_name=model.name,
        dimensionality=model.dimensionality,
        solver_version=str(ops.version()),
        analysis_settings={
            'system': 'Umfpack',
            'numberer': 'RCM',
            'constraints': ['Transformation'],
            'algorithm': 'KrylovNewton',
            'test': ['EnergyIncr', 1.0e-8, 20, 0],
            'integrator': 'LoadControl',
            'analysis_type': 'sequential_static_continuation',
        },
    )
    analysis = Analysis(model=model, settings=native_settings)
    active = next(iter(outcomes.stages.values()))
    active.status = 'running'
    try:
        analysis.opensees_define_model()
        analysis.opensees_define_node_restraints(cases[0].fixed_supports, {})
        for active, case in zip(outcomes.stages.values(), cases, strict=True):
            active.status = 'running'
            if active.pattern_tag > 1:
                # Freeze every existing pattern before adding a new distinct
                # pattern. Reset pseudo-time, not the committed deformed state.
                ops.loadConst('-time', 0.0)
                ops.wipeAnalysis()
            analysis.opensees_define_loads(
                case.load_registry.nodal_loads,
                case.load_registry.component_udl,
                amplification_factor=active.stage.load_scale,
                time_series_tag=active.pattern_tag,
                pattern_tag=active.pattern_tag,
            )
            _configure_analysis(active.stage.steps)
            _run_stage(active, model, node_ids, element_ids)
            active.status = 'succeeded'
    except Exception as exc:
        active.status = 'failed'
        active.error = str(exc) or type(exc).__name__
        raise StaticSequenceError(
            active.stage.case_name, outcomes, active.error
        ) from exc
    finally:
        ops.wipe()
    return outcomes
