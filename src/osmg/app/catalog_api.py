"""Local read-only elastic W-shape preview using the canonical catalog."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from fastapi import HTTPException

from osmg.app.schemas import JsonModel, Name, Positive, SectionInput
from osmg.app.section_catalog import (
    CATALOG_SOURCE,
    MajorAxis,
    elastic_section,
    list_shapes,
    query_shape,
)

if TYPE_CHECKING:
    from fastapi import FastAPI


class CatalogListing(JsonModel):
    """Exact bundled shape labels."""

    source: str
    shapes: list[str]


class CatalogRequest(JsonModel):
    """Explicit properties and assignment for a new elastic section."""

    shape: Name
    name: Name
    units: Literal['lb-in', 'lb-ft', 'kip-in', 'kip-ft', 'N-m', 'kN-m']
    e_mod: Positive
    g_mod: Positive
    major_axis: MajorAxis


class CatalogPreview(JsonModel):
    """Resolved catalog label and canonical section data."""

    source: str
    shape: str
    section: SectionInput


def register_catalog_routes(app: FastAPI) -> None:
    """Register read-only catalog and section conversion routes."""

    @app.get('/api/section-catalog', response_model=CatalogListing)
    def catalog_listing() -> CatalogListing:
        return CatalogListing(source=CATALOG_SOURCE, shapes=list(list_shapes()))

    @app.post('/api/section-catalog/preview', response_model=CatalogPreview)
    def catalog_preview(request: CatalogRequest) -> CatalogPreview:
        try:
            exact = query_shape(request.shape).name
            section = elastic_section(
                exact,
                name=request.name,
                units=request.units,
                e_mod=request.e_mod,
                g_mod=request.g_mod,
                major_axis=request.major_axis,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return CatalogPreview(source=CATALOG_SOURCE, shape=exact, section=section)
