"""Derived section-force curves from one already-converged static result."""

from __future__ import annotations

import math
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field, FiniteFloat

from osmg.analysis.frame_results import uniform_member_actions
from osmg.app.schemas import (
    MAX_STEPS,
    AnalysisProvenance,
    AnalyzeRequest,
    ForceComponent,
    JsonModel,
    MemberEndActions,
    Name,
    analyze_input_sha256,
)
from osmg.app.worker import _build
from osmg.core.common import NDM
from osmg.model_objects.element import ElasticBeamColumn

Station = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
_COMPONENTS = {
    2: ('Fx', 'Fy', 'Mz'),
    3: ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'),
}
_FACTOR_TOLERANCE = 1e-8
_LOAD_CONTROL_FIELDS = 2


class MemberDemandRequest(JsonModel):
    """Request one member's cut forces from an existing native result."""

    request: AnalyzeRequest
    provenance: AnalysisProvenance
    member: Name
    step_number: int = Field(ge=1, le=MAX_STEPS)
    load_factor: FiniteFloat
    end_actions: MemberEndActions
    stations: list[Station] = Field(
        default_factory=lambda: [i / 20 for i in range(21)],
        min_length=1,
        max_length=201,
    )


class DemandSample(JsonModel):
    """Section cut resultants at one normalized station and physical distance."""

    station: Station
    distance: FiniteFloat
    actions: dict[ForceComponent, FiniteFloat]


class DemandExtrema(JsonModel):
    """Signed exact extremes, including possible interior governing stations."""

    min: FiniteFloat
    min_station: Station
    min_distance: FiniteFloat
    max: FiniteFloat
    max_station: Station
    max_distance: FiniteFloat


class MemberDemandResponse(JsonModel):
    """Derived demands and source traceability, not a new solver result."""

    member: str
    case_name: str
    run_id: str
    input_sha256: str
    step_number: int
    load_factor: FiniteFloat
    unit_system: str
    member_length: FiniteFloat
    local_uniform_load: list[FiniteFloat]
    components: list[ForceComponent]
    samples: list[DemandSample]
    extrema: dict[ForceComponent, DemandExtrema]
    convention: str = 'Native local cut acting on the left-hand part from end i; positive Fx is tension. Force and moment components use model units; uniform load uses force per length.'
    method: Literal['derived_linear_uniform_member'] = (
        'derived_linear_uniform_member'
    )


def _check_source(source: MemberDemandRequest) -> float:
    request = source.request
    provenance = source.provenance
    if provenance.input_sha256 != analyze_input_sha256(request):
        msg = (
            'Source input fingerprint does not match the validated analysis request.'
        )
        raise ValueError(msg)
    if (
        provenance.unit_system != request.units
        or not provenance.run_id.strip()
        or provenance.completed_steps != request.steps
        or source.step_number > request.steps
        or not math.isclose(
            provenance.final_load_factor, 1.0, abs_tol=_FACTOR_TOLERANCE, rel_tol=0.0
        )
    ):
        msg = 'Source provenance does not describe a completed analysis of this request.'
        raise ValueError(msg)
    settings = provenance.analysis_settings
    integrator = settings.get('integrator')
    if (
        settings.get('num_steps') != request.steps
        or settings.get('record_frame_end_actions') is not True
        or settings.get('ignore_by_tag') != []
        or settings.get('restrict_dof') is not None
    ):
        msg = 'Source settings are not the supported native static load-control schedule.'
        raise ValueError(msg)
    if (
        not isinstance(integrator, list)
        or len(integrator) != _LOAD_CONTROL_FIELDS
        or integrator[0] != 'LoadControl'
        or type(integrator[1]) not in {int, float}
        or not math.isclose(
            integrator[1],
            1.0 / request.steps,
            abs_tol=_FACTOR_TOLERANCE,
            rel_tol=0.0,
        )
    ):
        msg = 'Source integrator is not the supported native load-control schedule.'
        raise ValueError(msg)
    factor = source.step_number / request.steps
    if not math.isclose(
        source.load_factor, factor, abs_tol=_FACTOR_TOLERANCE, rel_tol=0.0
    ):
        msg = 'Selected step and source load factor do not agree.'
        raise ValueError(msg)
    return factor


def derive_member_demands(source: MemberDemandRequest) -> MemberDemandResponse:
    """Compute section forces and exact extrema without a native solve.

    Rebuild only the OSMG model and load definitions from the exact hashed
    source request. Scale the actual builder case UDL by the verified recorded
    load factor. The native helper checks supported linear geometry and end
    equilibrium. Supplied end-action values/provenance are not authenticated;
    callers must use the actual output of the corresponding native analysis.

    Raises:
        ValueError: Source mismatch, unsupported member or invalid end actions.
    """
    factor = _check_source(source)
    request = source.request
    builder = _build(request)
    if source.member not in builder.members:
        msg = 'Selected member is absent from the source analysis request.'
        raise ValueError(msg)
    assembly = builder.members[source.member]
    if len(assembly.elements) != 1:
        msg = 'Demand diagrams require exactly one native beam per named member.'
        raise ValueError(msg)
    element = next(iter(assembly.elements.values()))
    if not isinstance(element, ElasticBeamColumn):
        msg = 'Demand diagrams require a standard linear elastic beam.'
        raise ValueError(msg)  # noqa: TRY004
    dimension = NDM[builder.model.dimensionality]
    components = _COMPONENTS[dimension]
    actions = source.end_actions
    if set(actions.i) != set(components) or set(actions.j) != set(components):
        msg = 'Source end actions must contain exactly the native member component labels.'
        raise ValueError(msg)
    row = pd.Series(
        [
            getattr(actions, end)[component]
            for end in ('i', 'j')
            for component in components
        ],
        index=pd.MultiIndex.from_tuples(
            [
                (element.uid, end, component)
                for end in ('i', 'j')
                for component in components
            ],
            names=('element', 'end', 'component'),
        ),
    )
    loads = builder.load_cases.static[request.case_name].load_registry.component_udl
    global_udl = loads.get(assembly.uid, (0.0,) * dimension)
    result = uniform_member_actions(
        row,
        element,
        uniform_load=tuple(factor * value for value in global_udl),
        load_coordinates='global',
        stations=source.stations,
        member_has_only_uniform_loads=True,
    )
    length = element.clear_length()
    return MemberDemandResponse.model_validate(
        {
            'member': source.member,
            'case_name': request.case_name,
            'run_id': source.provenance.run_id,
            'input_sha256': source.provenance.input_sha256,
            'step_number': source.step_number,
            'load_factor': factor,
            'unit_system': request.units,
            'member_length': length,
            'local_uniform_load': list(result.local_uniform_load),
            'components': list(components),
            'samples': [
                {
                    'station': station,
                    'distance': station * length,
                    'actions': row.to_dict(),
                }
                for station, row in result.samples.iterrows()
            ],
            'extrema': result.extrema.to_dict(orient='index'),
        }
    )
