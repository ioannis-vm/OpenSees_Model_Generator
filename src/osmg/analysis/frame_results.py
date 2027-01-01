"""Explicit native frame end actions and uniform-load section resultants.

OpenSees' localForce response is the element resisting force vector
in the local element coordinate system. It consists of the actions at
end i followed by the actions at end j, not the basic-system forces or
the signed section forces used in a conventional beam diagram.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from osmg.analysis.recorders import ElementRecorder
from osmg.core.common import TWO_DIMENSIONAL
from osmg.geometry.transformations import (
    transformation_matrix,
    transformation_matrix_2d,
)
from osmg.model_objects.element import DispBeamColumn, ElasticBeamColumn
from osmg.model_objects.section import ElasticSection

if TYPE_CHECKING:
    from collections.abc import Iterable

    from osmg.core.model import Model

_FRAME_NODES = 2
_LOCAL_COMPONENTS = {
    '2D Frame': ('Fx', 'Fy', 'Mz'),
    '3D Frame': ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'),
}


def _response_labels(components: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        f'{end}_{component}' for end in ('i', 'j') for component in components
    )


def frame_local_force_recorder(
    model: Model,
    *,
    file_name: str = 'frame_end_actions',
    ignore_by_tag: set[str] | None = None,
) -> ElementRecorder:
    """Construct a labeled native localForce recorder for standard elastic members.

    The recorder includes active ElasticBeamColumn and elastic-section
    DispBeamColumn elements, but not bars, shells, modified-stiffness
    elements or arbitrary generic elements.

    Raises:
        ValueError: If the domain is not a frame, no matching elements exist,
            or element UIDs are not unique.
    """
    components = _LOCAL_COMPONENTS.get(model.dimensionality)
    if components is None:
        msg = 'Native frame end actions require a 2D or 3D frame model.'
        raise ValueError(msg)
    tags = []
    for assembly in model.components.values():
        if ignore_by_tag and assembly.tags & ignore_by_tag:
            continue
        for element in assembly.elements.values():
            if not isinstance(element, (ElasticBeamColumn, DispBeamColumn)):
                continue
            if (
                element.visibility.skip_opensees_definition
                or not isinstance(element.section, ElasticSection)
                or (
                    isinstance(element, ElasticBeamColumn)
                    and element.modified_stiffness_config is not None
                )
            ):
                continue
            tags.append(element.uid)
    if not tags or len(tags) != len(set(tags)):
        msg = 'Frame end actions require one or more distinct supported frame elements.'
        raise ValueError(msg)
    return ElementRecorder(
        uid_generator=model.uid_generator,
        file_name=file_name,
        recorder_type='Element',
        elements=tuple(tags),
        element_arguments=('localForce',),
        number_of_significant_digits=12,
        output_time=True,
        response_components={tag: _response_labels(components) for tag in tags},
    )


def frame_end_actions(recorder: ElementRecorder) -> pd.DataFrame:
    """Decode labeled local resisting actions as (element, end, component).

    End i and j follow the original connectivity, not a spatial
    sorting convention. Forces and moments use the signs of the local axes
    at both ends. For example, axial tension is negative Fx at i and
    positive Fx at j. Values use the model's consistent units.

    Raises:
        ValueError: If the recorded response is not a compatible local force
            response or contains invalid/incomplete results.
    """
    schema = recorder.response_components
    if (
        recorder.recorder_type != 'Element'
        or recorder.element_arguments != ('localForce',)
        or schema is None
        or not recorder.elements
        or set(schema) != set(recorder.elements)
    ):
        msg = 'Expected an explicitly labeled native frame localForce recorder.'
        raise ValueError(msg)
    known_labels = {_response_labels(c): c for c in _LOCAL_COMPONENTS.values()}
    headers = []
    expected_raw_headers = []
    for element in recorder.elements:
        components = known_labels.get(tuple(schema[element]))
        if components is None:
            msg = f'Element {element} does not have a known frame end-action schema.'
            raise ValueError(msg)
        for end in ('i', 'j'):
            for component in components:
                headers.append((element, end, component))
                expected_raw_headers.append((element, f'{end}_{component}'))
    data = recorder.get_data()
    if (
        data.empty
        or list(data.columns) != expected_raw_headers
        or not np.isfinite(data.to_numpy(dtype=float)).all()
    ):
        msg = 'Frame end-action output is empty, invalid or inconsistent with its schema.'
        raise ValueError(msg)
    data.columns = pd.MultiIndex.from_tuples(
        headers, names=('element', 'end', 'component')
    )
    return data


def _member_geometry(
    element: ElasticBeamColumn,
) -> tuple[int, float, tuple[str, ...]]:
    if (
        not isinstance(element, ElasticBeamColumn)
        or not isinstance(element.section, ElasticSection)
        or element.modified_stiffness_config is not None
        or element.geomtransf.transf_type != 'Linear'
        or any(
            np.any(offset)
            for offset in (element.geomtransf.offset_i, element.geomtransf.offset_j)
        )
    ):
        msg = (
            'Only standard linear elastic beams without rigid offsets are supported.'
        )
        raise ValueError(msg)
    if len(element.nodes) != _FRAME_NODES:
        msg = 'A frame element must reference two connected nodes.'
        raise ValueError(msg)
    dimension = len(element.nodes[0].coordinates)
    components = _LOCAL_COMPONENTS.get(f'{dimension}D Frame')
    if components is None or len(element.nodes[1].coordinates) != dimension:
        msg = 'A frame element must have consistent two- or three-dimensional coordinates.'
        raise ValueError(msg)
    length = element.clear_length()
    if not np.isfinite(length) or length <= 0.0:
        msg = 'A positive finite member length is required.'
        raise ValueError(msg)
    return dimension, length, components


def _member_stations(stations: Iterable[float]) -> tuple[float, ...]:
    try:
        positions = np.asarray(tuple(stations), dtype=float)
    except (TypeError, ValueError) as exc:
        msg = 'Stations must be finite normalized locations from 0 through 1.'
        raise ValueError(msg) from exc
    if (
        positions.ndim != 1
        or not positions.size
        or not np.isfinite(positions).all()
        or np.any((positions < 0.0) | (positions > 1.0))
    ):
        msg = 'Stations must be finite normalized locations from 0 through 1.'
        raise ValueError(msg)
    return tuple(positions)


def _member_end_actions(
    end_actions: pd.Series, uid: int, components: tuple[str, ...]
) -> np.ndarray:
    keys = [(uid, end, comp) for end in ('i', 'j') for comp in components]
    if (
        not isinstance(end_actions.index, pd.MultiIndex)
        or end_actions.index.names != ['element', 'end', 'component']
        or not end_actions.index.is_unique
    ):
        msg = 'The result row does not have unique labeled frame end actions.'
        raise ValueError(msg)
    try:
        actions = end_actions.loc[keys].to_numpy(dtype=float).reshape(2, -1)
    except (KeyError, ValueError) as exc:
        msg = 'The result row does not describe the requested member.'
        raise ValueError(msg) from exc
    if not np.isfinite(actions).all():
        msg = 'End-action data must be finite.'
        raise ValueError(msg)
    return actions


@dataclass(frozen=True)
class UniformMemberResult:
    """Local section-force samples and signed extrema of the exact polynomials.

    Samples and governing stations use normalized distance from end i, in
    [0, 1]; the extrema table also gives governing dimensional distance.
    Forces and moments use model force and force-length units, respectively.
    The uniform-load tuple is force per unit length in native local axes.
    """

    samples: pd.DataFrame
    extrema: pd.DataFrame
    local_uniform_load: tuple[float, ...]


def _local_uniform_load(
    element: ElasticBeamColumn,
    uniform_load: Iterable[float],
    *,
    load_coordinates: Literal['global', 'local'],
    dimension: int,
) -> np.ndarray:
    try:
        load = np.asarray(tuple(uniform_load), dtype=float)
    except (TypeError, ValueError) as exc:
        msg = 'Uniform member load must be a finite vector of spatial force intensities.'
        raise ValueError(msg) from exc
    if load.shape != (dimension,) or not np.isfinite(load).all():
        msg = (
            f'Uniform member load must contain {dimension} finite force intensities.'
        )
        raise ValueError(msg)
    if load_coordinates == 'local':
        return load
    if load_coordinates != 'global':
        msg = 'Uniform member load coordinates must be explicitly global or local.'
        raise ValueError(msg)
    # Identical global-to-local transformation to
    # BeamColumnAssembly.calculate_element_udl and the native eleLoad command.
    transf = element.geomtransf
    if dimension == TWO_DIMENSIONAL:
        basis = transformation_matrix_2d(transf.x_axis, transf.z_axis)
    else:
        if transf.y_axis is None:
            msg = 'A 3D member requires all three local axes.'
            raise ValueError(msg)
        basis = transformation_matrix(transf.x_axis, transf.y_axis, transf.z_axis)
    if (
        basis.shape != (dimension, dimension)
        or not np.isfinite(basis).all()
        or not np.allclose(basis @ basis.T, np.eye(dimension))
        or not np.isclose(np.linalg.det(basis), 1.0)
    ):
        msg = 'Global uniform-load transformation requires a right-handed orthonormal frame.'
        raise ValueError(msg)
    return basis @ load


def _polynomial_coefficients(
    actions: np.ndarray,
    load: np.ndarray,
    length: float,
    dimension: int,
) -> np.ndarray:
    # Coefficients of normalized station s = x / L:
    # F(s) = -F_i - q L s
    # M(s) = -M_i + L s (e_x cross F_i) + L² s² / 2 (e_x cross q).
    coeff = np.zeros((3, actions.shape[1]))
    coeff[0] = -actions[0]
    coeff[1, :dimension] = -load * length
    if dimension == TWO_DIMENSIONAL:
        coeff[1, 2] = length * actions[0, 1]
        coeff[2, 2] = 0.5 * length * (length * load[1])
    else:
        coeff[1, 4] = -length * actions[0, 2]
        coeff[1, 5] = length * actions[0, 1]
        coeff[2, 4] = -0.5 * length * (length * load[2])
        coeff[2, 5] = 0.5 * length * (length * load[1])
    if not np.isfinite(coeff).all():
        msg = 'Member section-force polynomial is not finite.'
        raise ValueError(msg)
    return coeff


def _evaluate_polynomial(coeff: np.ndarray, station: float) -> np.ndarray:
    return coeff[0] + station * (coeff[1] + station * coeff[2])


def _check_member_equilibrium(
    actions: np.ndarray,
    coeff: np.ndarray,
    dimension: int,
    load: np.ndarray,
) -> None:
    end = _evaluate_polynomial(coeff, 1.0)
    # Native recorder has 12 significant digits; use group-relative tolerance
    # in consistent force and moment units, INCLUDING polynomial terms to
    # accommodate cancellation at zero-moment simple supports.
    for component_slice in (slice(0, dimension), slice(dimension, actions.shape[1])):
        scale = max(
            np.max(np.abs(actions[:, component_slice])),
            np.max(np.abs(coeff[:, component_slice])),
        )
        if not np.allclose(
            end[component_slice],
            actions[1, component_slice],
            rtol=1e-8,
            atol=1e-8 * scale,
        ):
            kind = 'uniform-member' if np.any(load) else 'unloaded-member'
            msg = f'Native end actions violate {kind} equilibrium.'
            raise ValueError(msg)


def _exact_extrema(
    coeff: np.ndarray,
    components: tuple[str, ...],
    length: float,
) -> pd.DataFrame:
    rows = []
    for c0, c1, c2 in coeff.T:
        # Each component is linear or quadratic; only an interior zero of
        # its derivative can govern beyond the two endpoints.
        stations = [0.0, 1.0]
        if c2:
            interior = (-0.5 * c1) / c2
            if 0.0 < interior < 1.0:
                stations.insert(1, float(interior))
        values = [float(c0 + s * (c1 + s * c2)) for s in stations]
        if not np.isfinite(values).all():
            msg = 'Member section-force extrema are not finite.'
            raise ValueError(msg)
        minimum = int(np.argmin(values))
        maximum = int(np.argmax(values))
        s_min, s_max = stations[minimum], stations[maximum]
        rows.append(
            {
                'min': values[minimum],
                'min_station': s_min,
                'min_distance': s_min * length,
                'max': values[maximum],
                'max_station': s_max,
                'max_distance': s_max * length,
            }
        )
    return pd.DataFrame(rows, index=pd.Index(components, name='component'))


def uniform_member_actions(
    end_actions: pd.Series,
    element: ElasticBeamColumn,
    *,
    uniform_load: Iterable[float],
    load_coordinates: Literal['global', 'local'],
    stations: Iterable[float],
    member_has_only_uniform_loads: bool,
) -> UniformMemberResult:
    """Compute and sample native local section cut resultants and exact extrema.

    Supply the signed uniform force per unit clear member length at the
    recorded load factor, in model-global or native local coordinates. Nodal
    loads are already represented in the native end actions. The caller MUST
    affirm that the member has no other distributed/point member loads,
    dynamic inertia or initial strains; concentrated nodal loads are fine.

    Supported: standard linear ElasticBeamColumn, no rigid offsets, constant
    uniformly distributed forces throughout the member. No design checks,
    capacity or stress calculations are performed.

    The cut acts on the left-hand portion, with +Fx indicating axial tension.
    At physical distance x measured along local +x, F_cut = -F_i - q*x and
    M_cut = -M_i + x*(e_x cross F_i) + x²/2*(e_x cross q). The end-j limit
    must match native resisting actions. The extrema search evaluates the
    endpoints and each exact interior stationary point, regardless of which
    sample stations were chosen. Ties select the earliest equal station.

    Raises:
        ValueError: Ineligible member, inconsistent loading/equilibrium,
            or invalid loads, stations or result data.
    """
    if member_has_only_uniform_loads is not True:
        msg = 'Section resultants require explicit confirmation of only uniform member loads.'
        raise ValueError(msg)
    dimension, length, components = _member_geometry(element)
    sample_stations = _member_stations(stations)
    actions = _member_end_actions(end_actions, element.uid, components)
    load = _local_uniform_load(
        element, uniform_load, load_coordinates=load_coordinates, dimension=dimension
    )
    coeff = _polynomial_coefficients(actions, load, length, dimension)
    _check_member_equilibrium(actions, coeff, dimension, load)
    samples = pd.DataFrame(
        [_evaluate_polynomial(coeff, station) for station in sample_stations],
        index=pd.Index(sample_stations, name='station'),
        columns=pd.Index(components, name='component'),
    )
    if not np.isfinite(samples.to_numpy()).all():
        msg = 'Sampled member section forces are not finite.'
        raise ValueError(msg)
    extrema = _exact_extrema(coeff, components, length)
    return UniformMemberResult(samples, extrema, tuple(load))


def sample_unloaded_member_actions(
    end_actions: pd.Series,
    element: ElasticBeamColumn,
    *,
    stations: Iterable[float],
    member_has_no_member_loads: bool,
) -> pd.DataFrame:
    """Sample section resultants at normalized stations of an unloaded member.

    The caller MUST affirm that no distributed/point member loads, initial
    strains, or inertial forces act along this member. Only a standard linear
    ElasticBeamColumn without offsets is supported. This is not a general
    diagram interpolator.

    The cut acts on the left-side segment and has positive axial force for
    tension. For each station x along local +x, F_cut = -F_i and
    M_cut = -M_i + x * (e_x cross F_i). The x=1 result must match the native
    j-end action; this equilibrium check catches unsupported load states.

    Returns:
        A table indexed by normalized station, with components representing
        cut resultants in local coordinates. This is distinct from the native
        nodal-end resisting-action sign convention.

    Raises:
        ValueError: If the member is ineligible, the stations are invalid or
            native end-action equilibrium is inconsistent with the assumptions.
    """
    if member_has_no_member_loads is not True:
        msg = 'Section resultants require explicit confirmation of no member loads.'
        raise ValueError(msg)
    dimension, _, _ = _member_geometry(element)
    return uniform_member_actions(
        end_actions,
        element,
        uniform_load=(0.0,) * dimension,
        load_coordinates='local',
        stations=stations,
        member_has_only_uniform_loads=True,
    ).samples
