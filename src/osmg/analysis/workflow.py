"""Named static load cases, recorded results, and run provenance.

OpenSees uses a process-wide domain; cases are run sequentially and independently
at full load factor. No unit conversion or linear superposition is implicit.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from osmg.analysis.continuum_results import POINT_RECORDERS, native_point_recorders
from osmg.analysis.frame_results import frame_end_actions, frame_local_force_recorder
from osmg.analysis.recorders import ElementRecorder, NodeRecorder
from osmg.analysis.solver import Analysis, AnalysisSettings
from osmg.core.common import NDF, NDM
from osmg.core.osmg_collections import BeamColumnAssembly
from osmg.model_objects.element import GenericElement

if TYPE_CHECKING:
    from osmg.analysis.load_case import LoadCaseRegistry, StaticLoadCase
    from osmg.analysis.recorders import Recorder
    from osmg.core.model import Model


@dataclass(frozen=True)
class StaticCaseOptions:
    """Analysis configuration for a named static case."""

    num_steps: int = 1
    settings: AnalysisSettings = field(default_factory=AnalysisSettings)
    # Optional native localForce recording for active supported frame elements.
    record_frame_end_actions: bool = False
    record_element_nodal_actions: bool = False
    # Native integration-point responses also require the global forces recorder.
    record_element_point_responses: bool = False


@dataclass(frozen=True)
class NodeResultRequest:
    """Record displacements or reactions at specified node UIDs and DOFs."""

    name: str
    nodes: tuple[int, ...]
    dofs: tuple[int, ...]
    response: Literal['disp', 'reaction'] = 'disp'


@dataclass
class StaticCaseResult:
    """A case outcome and the path to its on-disk manifest."""

    name: str
    directory: Path
    status: Literal['running', 'succeeded', 'failed'] = 'running'
    analysis: Analysis | None = None
    error: str | None = None

    @property
    def manifest_path(self) -> Path:
        """Path of the case manifest."""
        return self.directory / 'manifest.json'


@dataclass
class StaticAnalysisResults:
    """Result set for one batch of independently executed static cases."""

    directory: Path
    requested_cases: tuple[str, ...]
    cases: dict[str, StaticCaseResult] = field(default_factory=dict)

    @property
    def analyses(self) -> dict[str, Analysis]:
        """Successfully completed analyses."""
        return {
            name: case.analysis
            for name, case in self.cases.items()
            if case.status == 'succeeded' and case.analysis is not None
        }

    def final_table(
        self,
        recorder_name: str = 'default_node',
        case_names: tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        """Return named-case rows and node/DOF columns at full load factor.

        If any requested case failed or was not run, raise instead of silently
        discarding it. Use case_names to explicitly select a successful subset.

        Raises:
          ValueError: If no cases are selected, a case failed, the recorder is
            unavailable, or recorder columns cannot be matched across cases.
          TypeError: If the selected recorder is not a node recorder.
        """
        names = self.requested_cases if case_names is None else case_names
        if not names or len(set(names)) != len(names):
            msg = 'Select one or more distinct successful cases.'
            raise ValueError(msg)
        rows = []
        for name in names:
            case = self.cases.get(name)
            if case is None or case.status != 'succeeded' or case.analysis is None:
                msg = f'Case {name!r} has no successful static result.'
                raise ValueError(msg)
            recorder = case.analysis.recorders.get(recorder_name)
            if recorder is None:
                msg = f'Case {name!r} has no recorder {recorder_name!r}.'
                raise ValueError(msg)
            if not isinstance(recorder, NodeRecorder):
                msg = f'Recorder {recorder_name!r} in case {name!r} is not a node recorder.'
                raise TypeError(msg)
            values = _validated_node_data(recorder).iloc[-1]
            if rows and not values.index.equals(rows[0].index):
                msg = f'Node recorder columns do not match for case {name!r}.'
                raise ValueError(msg)
            rows.append(values)
        return pd.DataFrame(rows, index=pd.Index(names, name='case'))

    def envelope(
        self,
        recorder_name: str = 'default_node',
        case_names: tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        """Return signed final-step extrema and governing cases per node/DOF.

        This is an envelope of independent case results, not a load
        combination or a response-history envelope.
        """
        table = self.final_table(recorder_name, case_names)
        return pd.DataFrame(
            {
                'min': table.min(),
                'min_case': table.idxmin(),
                'max': table.max(),
                'max_case': table.idxmax(),
            }
        )


class StaticBatchError(RuntimeError):
    """A static batch failed; the result set contains attempted case outcomes."""

    def __init__(
        self, case: StaticCaseResult, results: StaticAnalysisResults
    ) -> None:
        """Initialize the exception and retain the partial result set."""
        super().__init__(
            f'Static case {case.name!r} failed: {case.error}. See {case.manifest_path}.'
        )
        self.results = results


def _safe_name(name: str) -> None:
    """Require a name that can safely be used as part of a file path.

    Raises:
      ValueError: If the name cannot be used safely as a file name.
    """
    if (
        not name
        or name in {'.', '..'}
        or name[-1] in {'.', ' '}
        or any(ch in '<>:"/\\|?*' or not ch.isprintable() for ch in name)
    ):
        msg = f'Invalid case or recorder name: {name!r}.'
        raise ValueError(msg)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _write_manifest(path: Path, manifest: dict[str, object]) -> None:
    """Write a complete manifest atomically within the case directory."""
    temp_path = path.with_suffix('.tmp')
    temp_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temp_path.replace(path)


def _model_identity(model: Model) -> dict[str, object]:
    nodes = model.get_all_nodes()
    elements = [
        (
            element.uid,
            element.native_name
            if isinstance(element, GenericElement)
            else type(element).__name__,
            tuple(node.uid for node in element.nodes),
        )
        for component in model.components.values()
        for element in component.elements.values()
    ]
    topology = {
        'nodes': [
            (uid, tuple(map(float, node.coordinates)))
            for uid, node in sorted(nodes.items())
        ],
        'elements': sorted(elements),
    }
    payload = json.dumps(topology, sort_keys=True, allow_nan=False).encode()
    return {
        'name': model.name,
        'dimensionality': model.dimensionality,
        'node_count': len(nodes),
        'element_count': len(elements),
        'topology_sha256': hashlib.sha256(payload).hexdigest(),
        'fingerprint_scope': 'Node IDs and coordinates, element IDs, types and connectivity only; not material or section properties.',
    }


def _load_inputs(load_case: StaticLoadCase) -> dict[str, object]:
    return {
        'nodal_loads': {
            str(uid): list(map(float, values))
            for uid, values in load_case.load_registry.nodal_loads.items()
        },
        'component_udl': {
            str(uid): list(map(float, values))
            for uid, values in load_case.load_registry.component_udl.items()
        },
        'fixed_supports': {
            str(uid): list(map(bool, values))
            for uid, values in load_case.fixed_supports.items()
        },
        'elastic_supports': {
            str(uid): [float(value) for value in values]
            for uid, values in load_case.elastic_supports.items()
        },
        'rigid_diaphragm': {
            str(uid): list(values)
            for uid, values in load_case.rigid_diaphragm.items()
        },
    }


def _validate_node_inputs(
    load_case: StaticLoadCase,
    options: StaticCaseOptions,
    ndf: int,
    active_nodes: set[int],
) -> None:
    for label, vectors in (
        ('nodal load', load_case.load_registry.nodal_loads),
        ('fixed support', load_case.fixed_supports),
        ('elastic support', load_case.elastic_supports),
    ):
        for uid, vector in vectors.items():
            if uid not in active_nodes or len(vector) != ndf:
                msg = f'Invalid {label} at node {uid}; expected an active node and {ndf} entries.'
                raise ValueError(msg)
            if not np.isfinite(np.asarray(vector, dtype=float)).all():
                msg = f'Nonfinite {label} at node {uid}.'
                raise ValueError(msg)
    if (
        options.settings.restrict_dof is not None
        and len(options.settings.restrict_dof) != ndf
    ):
        msg = f'The restrict_dof setting must contain {ndf} entries.'
        raise ValueError(msg)
    for parent, children in load_case.rigid_diaphragm.items():
        if not {parent, *children} <= active_nodes:
            msg = 'Rigid diaphragm references a node absent from the analysis.'
            raise ValueError(msg)


def _validate_recorder_names(
    options: StaticCaseOptions, requests: tuple[NodeResultRequest, ...]
) -> None:
    _safe_name(options.settings.log_file_name)
    reserved_files = {'manifest.json', 'manifest.tmp'}
    reserved_files.update(
        f'recorder_{request.name}.txt'.casefold() for request in requests
    )
    if not options.settings.disable_default_recorders:
        reserved_files.update(
            {'node_displacements', 'node_reactions', 'basic_forces'}
        )
    if options.record_frame_end_actions:
        reserved_files.add('frame_end_actions')
        if any(
            request.name.casefold() == 'frame_end_actions' for request in requests
        ):
            msg = 'The recorder name frame_end_actions is reserved for native frame end actions.'
            raise ValueError(msg)
    if (
        options.record_element_nodal_actions
        or options.record_element_point_responses
    ):
        reserved_files.add('element_nodal_actions')
        if any(
            request.name.casefold() == 'element_nodal_actions'
            for request in requests
        ):
            msg = 'The recorder name element_nodal_actions is reserved.'
            raise ValueError(msg)
    if options.record_element_point_responses:
        reserved_files.update(POINT_RECORDERS)
        if any(request.name.casefold() in POINT_RECORDERS for request in requests):
            msg = 'Native integration-point recorder names are reserved.'
            raise ValueError(msg)
    if options.settings.log_file_name.casefold() in reserved_files:
        msg = 'The log file name conflicts with a manifest or recorder.'
        raise ValueError(msg)


def _validate_case(
    load_case: StaticLoadCase,
    options: StaticCaseOptions,
    model: Model,
    requests: tuple[NodeResultRequest, ...],
) -> None:
    if load_case.model is not model:
        msg = 'The selected load case belongs to a different model.'
        raise ValueError(msg)
    if (
        isinstance(options.num_steps, bool)
        or not isinstance(options.num_steps, int)
        or options.num_steps < 1
    ):
        msg = 'The number of static steps must be a positive integer.'
        raise ValueError(msg)
    _validate_recorder_names(options, requests)
    if (
        not requests
        and options.settings.disable_default_recorders
        and not options.record_frame_end_actions
        and not options.record_element_nodal_actions
        and not options.record_element_point_responses
    ):
        msg = 'Request at least one recorder when default recorders are disabled.'
        raise ValueError(msg)
    ndf = NDF[model.dimensionality]
    active_nodes = set(model.get_all_nodes(options.settings.ignore_by_tag))
    _validate_node_inputs(load_case, options, ndf, active_nodes)
    ndm = NDM[model.dimensionality]
    for uid, vector in load_case.load_registry.component_udl.items():
        if (
            not isinstance(model.components.get(uid), BeamColumnAssembly)
            or len(vector) != ndm
            or not np.isfinite(np.asarray(vector, dtype=float)).all()
        ):
            msg = f'Invalid distributed load on component {uid}; expected a beam and {ndm} finite global force-per-length values.'
            raise ValueError(msg)
    _validate_requests(requests, ndf, active_nodes)


def _validate_requests(
    requests: tuple[NodeResultRequest, ...],
    ndf: int,
    active_nodes: set[int],
) -> None:
    for request in requests:
        if (
            not request.nodes
            or len(set(request.nodes)) != len(request.nodes)
            or not set(request.nodes) <= active_nodes
        ):
            msg = (
                f'Recorder {request.name!r} must reference distinct active node IDs.'
            )
            raise ValueError(msg)
        if (
            not request.dofs
            or len(set(request.dofs)) != len(request.dofs)
            or not set(request.dofs) <= set(range(1, ndf + 1))
        ):
            msg = (
                f'Recorder {request.name!r} must use distinct DOFs from 1 to {ndf}.'
            )
            raise ValueError(msg)
        if request.response not in {'disp', 'reaction'}:
            msg = f'Unsupported static node response: {request.response!r}.'
            raise ValueError(msg)


def _validated_node_data(recorder: NodeRecorder) -> pd.DataFrame:
    data = recorder.get_data()
    if (
        data.empty
        or not np.isfinite(data.to_numpy(dtype=float)).all()
        or not recorder.output_time
        or not np.isclose(float(data.index[-1]), 1.0, rtol=0.0, atol=1e-6)
    ):
        msg = f'Recorder {recorder.file_name!r} lacks a finite, converged full-load step.'
        raise RuntimeError(msg)
    return data


def _validate_frame_data(recorder: Recorder, num_steps: int) -> None:
    if not isinstance(recorder, ElementRecorder):
        msg = 'Expected native frame force recorder.'
        raise TypeError(msg)
    end_data = frame_end_actions(recorder)
    factors = np.arange(1, num_steps + 1) / num_steps
    if len(end_data) != num_steps or not np.allclose(
        end_data.index.to_numpy(dtype=float), factors, rtol=0.0, atol=1e-8
    ):
        msg = 'Frame end actions lack one or more converged load steps.'
        raise RuntimeError(msg)


def _native_nodal_recorder(
    model: Model, settings: AnalysisSettings
) -> ElementRecorder:
    """Record global resisting actions for supported, active continuum elements.

    Raises:
        ValueError: No supported continuum elements are present.
    """
    labels = {}
    for component in model.components.values():
        if component.tags & settings.ignore_by_tag:
            continue
        for element in component.elements.values():
            if (
                not isinstance(element, GenericElement)
                or element.visibility.skip_opensees_definition
            ):
                continue
            if element.native_name == 'ShellMITC4':
                components = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
            elif element.native_name == 'stdBrick':
                components = ('Fx', 'Fy', 'Fz')
            else:
                continue
            labels[element.uid] = tuple(
                f'node{i}_{dof}'
                for i in range(1, len(element.nodes) + 1)
                for dof in components
            )
    if not labels:
        msg = 'No supported continuum elements for native nodal actions.'
        raise ValueError(msg)
    return ElementRecorder(
        uid_generator=model.uid_generator,
        file_name='element_nodal_actions',
        recorder_type='Element',
        elements=tuple(labels),
        element_arguments=('forces',),
        number_of_significant_digits=12,
        output_time=True,
        response_components=labels,
    )


def _validate_native_data(recorder: Recorder, num_steps: int) -> None:
    if (
        not isinstance(recorder, ElementRecorder)
        or recorder.response_components is None
    ):
        msg = 'Expected labeled native element recorder.'
        raise TypeError(msg)
    data = recorder.get_data()
    expected = [
        (uid, label)
        for uid in recorder.elements
        for label in recorder.response_components[uid]
    ]
    if (
        list(data.columns) != expected
        or len(data) != num_steps
        or not np.isfinite(data.to_numpy(dtype=float)).all()
        or not np.allclose(
            data.index.to_numpy(dtype=float),
            np.arange(1, num_steps + 1) / num_steps,
            atol=1e-8,
            rtol=0.0,
        )
    ):
        msg = 'Native element response lacks one or more valid converged steps.'
        raise RuntimeError(msg)


def _recorder_info(recorder: Recorder, directory: Path) -> dict[str, object]:
    file_path = directory / recorder.file_name
    info: dict[str, object] = {
        'file': file_path.name,
        'exists': file_path.is_file(),
        'type': type(recorder).__name__,
    }
    if isinstance(recorder, NodeRecorder):
        info.update(
            {
                'nodes': list(recorder.nodes),
                'dofs': list(recorder.dofs),
                'response': recorder.response_type,
                'output_time': recorder.output_time,
            }
        )
    elif isinstance(recorder, ElementRecorder):
        info.update(
            {
                'elements': list(recorder.elements),
                'element_arguments': list(recorder.element_arguments),
                'response_components': recorder.response_components,
                'output_time': recorder.output_time,
            }
        )
    return info


def _define_element_recorders(
    analysis: Analysis,
    model: Model,
    settings: AnalysisSettings,
    options: StaticCaseOptions,
    *,
    record_nodal_actions: bool,
) -> None:
    if options.record_frame_end_actions:
        analysis.recorders['frame_end_actions'] = frame_local_force_recorder(
            model, ignore_by_tag=settings.ignore_by_tag
        )
    if record_nodal_actions:
        analysis.recorders['element_nodal_actions'] = _native_nodal_recorder(
            model, settings
        )
    if options.record_element_point_responses:
        # Evaluation of ShellMITC4's resisting forces refreshes its section
        # states. Native recorder insertion order must preserve this dependency.
        analysis.recorders.update(native_point_recorders(model, settings))


def _validate_case_recorders(
    analysis: Analysis,
    options: StaticCaseOptions,
) -> None:
    for name, recorder in analysis.recorders.items():
        if isinstance(recorder, NodeRecorder):
            _validated_node_data(recorder)
        elif name == 'frame_end_actions':
            _validate_frame_data(recorder, options.num_steps)
        elif name == 'element_nodal_actions' or name in POINT_RECORDERS:
            _validate_native_data(recorder, options.num_steps)


def _run_case(
    model: Model,
    load_case: StaticLoadCase,
    options: StaticCaseOptions,
    case: StaticCaseResult,
    requests: tuple[NodeResultRequest, ...],
    unit_system: str | None,
    model_identity: dict[str, object],
) -> None:
    case.directory.mkdir()
    settings = deepcopy(options.settings)
    settings.result_directory = str(case.directory)
    analysis = Analysis(model=model, settings=settings)
    for request in requests:
        analysis.recorders[request.name] = NodeRecorder(
            uid_generator=model.uid_generator,
            file_name=f'recorder_{request.name}.txt',
            recorder_type='Node',
            nodes=request.nodes,
            dofs=request.dofs,
            response_type=request.response,
            number_of_significant_digits=12,
            output_time=True,
        )
    record_nodal_actions = (
        options.record_element_nodal_actions
        or options.record_element_point_responses
    )
    _define_element_recorders(
        analysis, model, settings, options, record_nodal_actions=record_nodal_actions
    )
    manifest: dict[str, object] = {
        'schema_version': 1,
        'case_name': case.name,
        'analysis_type': 'Static',
        'status': 'running',
        'started_utc': _utc_now(),
        'model': model_identity,
        'unit_system': unit_system,
        'unit_policy': 'Input and output use consistent model units; no conversion.',
        'analysis_settings': {
            'num_steps': options.num_steps,
            'system': settings.system,
            'numberer': settings.numberer,
            'constraints': list(settings.constraints),
            'ignore_by_tag': sorted(settings.ignore_by_tag),
            'restrict_dof': settings.restrict_dof,
            'disable_default_recorders': settings.disable_default_recorders,
            'record_frame_end_actions': options.record_frame_end_actions,
            'record_element_nodal_actions': record_nodal_actions,
            'record_element_point_responses': options.record_element_point_responses,
            'test': ['EnergyIncr', 1e-8, 20, 3],
            'algorithm': 'KrylovNewton',
            'integrator': ['LoadControl', 1 / options.num_steps],
        },
        'load_case_inputs': _load_inputs(load_case),
        'result_directory': str(case.directory),
    }
    _write_manifest(case.manifest_path, manifest)
    try:
        analysis.run_static(load_case, num_steps=options.num_steps)
        _validate_case_recorders(analysis, options)
    except Exception as exc:  # noqa: BLE001
        # Failures belong to this case, not to the next independent domain.
        case.status = 'failed'
        case.error = f'{type(exc).__name__}: {exc}'
    else:
        case.status = 'succeeded'
        case.analysis = analysis
    manifest.update(
        {
            'finished_utc': _utc_now(),
            'status': case.status,
            'error': case.error,
            'log_file': settings.log_file_name,
            'final_load_factor': 1.0 if case.status == 'succeeded' else None,
            'recorders': {
                name: _recorder_info(rec, case.directory)
                for name, rec in analysis.recorders.items()
            },
        }
    )
    _write_manifest(case.manifest_path, manifest)


def _select_cases(
    registry: LoadCaseRegistry,
    cases: dict[str, StaticCaseOptions] | None,
    node_results: tuple[NodeResultRequest, ...],
) -> dict[str, StaticCaseOptions]:
    selected = (
        {name: StaticCaseOptions() for name in registry.static}
        if cases is None
        else dict(cases)
    )
    if len({name.casefold() for name in selected}) != len(selected):
        msg = 'Selected case names must also be distinct ignoring case.'
        raise ValueError(msg)
    names = {request.name.casefold() for request in node_results}
    if len(names) != len(node_results) or any(
        name.startswith('default_') for name in names
    ):
        msg = 'Recorder names must be distinct and not start with default_.'
        raise ValueError(msg)
    for request in node_results:
        _safe_name(request.name)
    for name, options in selected.items():
        _safe_name(name)
        if name not in registry.static:
            msg = f'Static load case {name!r} is not registered.'
            raise ValueError(msg)
        _validate_case(registry.static[name], options, registry.model, node_results)

    return selected


def run_static_cases(
    registry: LoadCaseRegistry,
    cases: dict[str, StaticCaseOptions] | None = None,
    *,
    results_directory: str | Path | None = None,
    node_results: tuple[NodeResultRequest, ...] = (),
    unit_system: str | None = None,
    continue_on_failure: bool = False,
) -> StaticAnalysisResults:
    """Execute a batch of named static load cases in independent directories.

    Cases defaults to all static registry entries, never implicitly running a
    modal or seismic case. An explicit results root overrides the registry's
    root; if neither is provided, a temporary root is created. Existing case directories
    are refused rather than overwriting or presenting stale recorder data.

    Raises:
      ValueError: For invalid case selection, settings, or recorder requests.
      StaticBatchError: On analysis failure unless continue_on_failure=True.
      FileExistsError: If a selected case directory already exists.
    """
    selected = _select_cases(registry, cases, node_results)
    if not selected:
        msg = 'No static load cases selected.'
        raise ValueError(msg)
    identity = _model_identity(registry.model)
    root_value = (
        results_directory
        if results_directory is not None
        else registry.result_setup.directory
    )
    root = Path(root_value or tempfile.mkdtemp(prefix='osmg-static-')).resolve()
    for name in selected:
        case_dir = root / f'Static_{name}'
        if case_dir.exists() or case_dir.is_symlink():
            msg = f'Case directory already exists: {case_dir}. Choose a new results directory.'
            raise FileExistsError(msg)
    root.mkdir(parents=True, exist_ok=True)
    registry.result_setup.directory = str(root)
    results = StaticAnalysisResults(root, tuple(selected))
    for name, options in selected.items():
        case = StaticCaseResult(name, root / f'Static_{name}')
        results.cases[name] = case
        _run_case(
            registry.model,
            registry.static[name],
            options,
            case,
            node_results,
            unit_system,
            identity,
        )
        if case.status == 'failed' and not continue_on_failure:
            raise StaticBatchError(case, results)
    return results
