"""Expose the explicit building-frame recipe as a model-only local API."""

from typing import TYPE_CHECKING

from fastapi import HTTPException

from osmg.app.building import BuildingModelInput, building_model
from osmg.app.schemas import ModelInput

if TYPE_CHECKING:
    from fastapi import FastAPI


def register_building_routes(application: 'FastAPI') -> None:
    """Register a pure template expansion endpoint, without solver or storage."""

    @application.post('/api/building-template', response_model=ModelInput)
    def expand(spec: BuildingModelInput) -> ModelInput:
        try:
            return building_model(spec)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
