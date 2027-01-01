"""Explicit native frame end actions and unloaded-member section resultants.

OpenSees' localForce response is the element resisting force vector
in the local element coordinate system. It consists of the actions at
end i followed by the actions at end j, not the basic-system forces or
the signed section forces used in a conventional beam diagram.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from osmg.analysis.recorders import ElementRecorder
from osmg.core.common import TWO_DIMENSIONAL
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


def _unloaded_member_geometry(
    element: ElasticBeamColumn,
    *,
    member_has_no_member_loads: bool,
) -> tuple[int, float, tuple[str, ...]]:
    if member_has_no_member_loads is not True:
        msg = 'Section resultants require explicit confirmation of no member loads.'
        raise ValueError(msg)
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
    dimension, length, components = _unloaded_member_geometry(
        element, member_has_no_member_loads=member_has_no_member_loads
    )
    stations = _member_stations(stations)
    actions = _member_end_actions(end_actions, element.uid, components)

    def cut_at(station: float) -> np.ndarray:
        result = -actions[0].copy()
        if dimension == TWO_DIMENSIONAL:
            result[2] += station * length * actions[0, 1]
        else:
            result[4] -= station * length * actions[0, 2]
            result[5] += station * length * actions[0, 1]
        return result

    end = cut_at(1.0)
    # Native recorder has 12 significant digits. Use relative tolerance
    # against the largest observed force or moment in each dimensional group,
    # rather than an absolute engineering-unit tolerance.
    for component_slice in (slice(0, dimension), slice(dimension, len(components))):
        scale = max(
            np.max(np.abs(actions[:, component_slice])),
            np.max(np.abs(end[component_slice])),
        )
        if not np.allclose(
            end[component_slice],
            actions[1, component_slice],
            rtol=1e-8,
            atol=1e-8 * scale,
        ):
            msg = 'Native end actions violate unloaded-member equilibrium.'
            raise ValueError(msg)
    return pd.DataFrame(
        [cut_at(station) for station in stations],
        index=pd.Index(stations, name='station'),
        columns=pd.Index(components, name='component'),
    )
