"""Typed, isolated native modal and response-spectrum HTTP execution."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import HTTPException
from pydantic import Field, FiniteFloat, ValidationError

from osmg.app.modal_workflow import (
    ModalRunRequest,
    RelativeRequest,
    _active_masses,
    _select,
    run_modal_workflow,
)
from osmg.app.model_document import model_sha256
from osmg.app.schemas import JsonModel, Name, Nonnegative, Positive, UnitSystem
from osmg.core.common import NDF, NDM

if TYPE_CHECKING:
    from threading import BoundedSemaphore

    from fastapi import FastAPI

Digest = Annotated[str, Field(pattern=r'^[a-f0-9]{64}$')]
RunId = Annotated[str, Field(pattern=r'^[a-f0-9]{32}$')]
NodeVector = dict[Name, list[FiniteFloat]]
NonnegativeNodeVector = dict[Name, list[Nonnegative]]


class DirectionProperties(JsonModel):
    """Mass participation for one translational excitation direction."""

    participation_factor: FiniteFloat
    effective_mass: Nonnegative
    effective_mass_fraction: Nonnegative | None
    total_directional_mass: Nonnegative


class ModeResult(JsonModel):
    """One native eigenvector and its mass properties."""

    mode: int = Field(ge=1)
    period: Positive
    eigenvector: NodeVector
    generalized_mass: Positive
    directions: dict[str, DirectionProperties]


class SpectrumModeProperties(JsonModel):
    """Signed generalized response and unsigned base-shear magnitude."""

    mode: int = Field(ge=1)
    period: Positive
    spectral_acceleration: Nonnegative
    generalized_mass: Positive
    participation_factor: FiniteFloat
    effective_mass: Nonnegative
    generalized_displacement: FiniteFloat
    base_shear_magnitude: Nonnegative


class ModalDisplacements(JsonModel):
    """Signed per-mode nodal pseudo-displacements."""

    mode: int = Field(ge=1)
    nodes: NodeVector


class RelativeResult(RelativeRequest):
    """Unsigned peak relative demand formed within each individual mode."""

    value: Nonnegative


class SpectrumResult(JsonModel):
    """Explicit SRSS response, not a simultaneous deformed shape."""

    method: Literal['SRSS']
    excitation_dof: int = Field(ge=1, le=3)
    modal_properties: list[SpectrumModeProperties]
    modal_displacements: list[ModalDisplacements]
    srss_displacements: NonnegativeNodeVector
    srss_relative_displacements: list[RelativeResult]
    limitations: str = Field(min_length=1)


class ModalRunResponse(JsonModel):
    """Complete native result with model and execution provenance."""

    kind: Literal['modal', 'spectrum']
    case_name: Name
    modal_case: Name
    mass_source: Name
    unit_system: UnitSystem
    model_sha256: Digest
    input_sha256: Digest
    run_id: RunId
    solver_version: str = Field(min_length=1)
    started_utc: str
    finished_utc: str
    modes: list[ModeResult]
    assumptions: str = Field(min_length=1)
    spectrum: SpectrumResult | None = None


def _validate_result(request: ModalRunRequest, result: ModalRunResponse) -> None:  # noqa: C901
    modal, spectrum = _select(request)
    model = request.model
    node_names = {node.name for node in model.nodes}
    ndf, ndm = NDF[model.dimensionality], NDM[model.dimensionality]
    mode_ids = list(range(1, modal.num_modes + 1))
    input_hash = hashlib.sha256(
        json.dumps(
            request.model_dump(mode='json'),
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        ).encode('utf-8')
    ).hexdigest()

    def valid_vector(vector: NodeVector) -> bool:
        return set(vector) == node_names and all(
            len(values) == ndf for values in vector.values()
        )

    msg = 'Native modal result does not match the request.'
    if (
        result.kind != request.kind
        or result.case_name != request.case_name
        or result.modal_case != modal.name
        or result.mass_source != modal.mass_source
        or result.unit_system != model.units
    ):
        raise ValueError(msg)
    if (
        result.model_sha256 != model_sha256(model)
        or result.input_sha256 != input_hash
    ):
        raise ValueError(msg)
    started = datetime.fromisoformat(result.started_utc)
    finished = datetime.fromisoformat(result.finished_utc)
    if (
        started.utcoffset() != UTC.utcoffset(None)
        or finished.utcoffset() != UTC.utcoffset(None)
        or finished < started
    ):
        raise ValueError(msg)
    if [mode.mode for mode in result.modes] != mode_ids:
        raise ValueError(msg)
    directions = {str(dof) for dof in range(1, ndm + 1)}
    for mode in result.modes:
        if not valid_vector(mode.eigenvector) or set(mode.directions) != directions:
            raise ValueError(msg)
    if spectrum is None:
        if result.spectrum is not None:
            raise ValueError(msg)
        return
    response = result.spectrum
    if response is None or response.excitation_dof != spectrum.excitation_dof:
        raise ValueError(msg)
    if [item.mode for item in response.modal_properties] != mode_ids:
        raise ValueError(msg)
    if any(
        item.period != mode.period
        or not math.isclose(
            item.generalized_mass, mode.generalized_mass, rel_tol=1e-12
        )
        for item, mode in zip(response.modal_properties, result.modes, strict=True)
    ):
        raise ValueError(msg)
    if [item.mode for item in response.modal_displacements] != mode_ids:
        raise ValueError(msg)
    if not all(valid_vector(item.nodes) for item in response.modal_displacements):
        raise ValueError(msg)
    if not valid_vector(response.srss_displacements):
        raise ValueError(msg)
    if [
        item.model_dump(exclude={'value'})
        for item in response.srss_relative_displacements
    ] != [item.model_dump() for item in request.relative]:
        raise ValueError(msg)


def register_modal_routes(app: FastAPI, workers: BoundedSemaphore) -> None:
    """Register native modal execution using the shared API worker budget."""

    @app.post(
        '/api/modal-run',
        response_model=ModalRunResponse,
        response_model_exclude_none=False,
        response_model_exclude_unset=True,
    )
    def modal_run(request: ModalRunRequest) -> ModalRunResponse:
        try:
            modal, _ = _select(request)
            _active_masses(request, modal)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not workers.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail='Analysis workers are busy. Try again shortly.',
            )
        try:
            try:
                payload = run_modal_workflow(request)
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except (ValueError, KeyError, TypeError, OSError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail='Modal solver did not return valid results.',
                ) from exc
            try:
                result = ModalRunResponse.model_validate(payload)
                _validate_result(request, result)
            except (ValidationError, ValueError, TypeError) as exc:
                raise HTTPException(
                    status_code=500,
                    detail='Modal solver returned an invalid result.',
                ) from exc
            return result
        finally:
            workers.release()
