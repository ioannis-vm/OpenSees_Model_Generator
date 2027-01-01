"""Typed, model-only REST endpoints for the explicitly enabled local store."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import HTTPException, Path, Query
from pydantic import Field, StringConstraints
from starlette.responses import JSONResponse

from osmg.app.project_store import (
    ProjectExistsError,
    ProjectNotFoundError,
    RevisionConflictError,
    StoreIntegrityError,
    diff_documents,
)
from osmg.app.schemas import JsonModel, ModelInput

if TYPE_CHECKING:
    from fastapi import FastAPI, Request

    from osmg.app.project_store import ProjectStore

ProjectID = Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9_-]{1,128}$')]
ProjectPath = Annotated[str, Path(pattern=r'^[A-Za-z0-9_-]{1,128}$')]
Revision = Annotated[int, Field(ge=1, le=(1 << 63) - 1)]
RevisionPath = Annotated[int, Path(ge=1, le=(1 << 63) - 1)]
RevisionQuery = Annotated[int, Query(ge=1, le=(1 << 63) - 1)]
Fingerprint = Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{64}$')]
Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]


class CreateProject(JsonModel):
    """Create an immutable initial model revision."""

    project_id: ProjectID | None = None
    document: ModelInput
    message: Message


class ExpectedHead(JsonModel):
    """Require both observed revision and content fingerprint."""

    expected_revision: Revision
    expected_fingerprint: Fingerprint
    message: Message


class CommitProject(ExpectedHead):
    """Commit a new model document against the observed head."""

    document: ModelInput


class RevertProject(ExpectedHead):
    """Append an exact earlier snapshot, preserving intervening history."""

    target_revision: Revision


class DiffModels(JsonModel):
    """Compare two standalone model definitions without saving either."""

    before: ModelInput
    after: ModelInput


def register_project_routes(  # noqa: C901
    application: FastAPI, store: ProjectStore | None
) -> None:
    """Register local project APIs before the optional static UI mount."""

    def required_store() -> ProjectStore:
        if store is None:
            raise HTTPException(
                status_code=503, detail='Project store is not configured.'
            )
        return store

    @application.exception_handler(RevisionConflictError)
    def revision_conflict(
        _request: Request, exc: RevisionConflictError
    ) -> JSONResponse:
        return JSONResponse(
            {
                'detail': {
                    'kind': 'revision_conflict',
                    'message': str(exc),
                    'project_id': exc.project_id,
                    'expected_revision': exc.expected_revision,
                    'expected_fingerprint': exc.expected_fingerprint,
                    'current_revision': exc.current_revision,
                    'current_fingerprint': exc.current_fingerprint,
                }
            },
            status_code=409,
        )

    @application.exception_handler(ProjectNotFoundError)
    def not_found(_request: Request, exc: ProjectNotFoundError) -> JSONResponse:
        return JSONResponse({'detail': str(exc)}, status_code=404)

    @application.exception_handler(ProjectExistsError)
    def project_exists(_request: Request, exc: ProjectExistsError) -> JSONResponse:
        return JSONResponse({'detail': str(exc)}, status_code=409)

    @application.exception_handler(StoreIntegrityError)
    @application.exception_handler(sqlite3.Error)
    def unavailable(_request: Request, _exc: Exception) -> JSONResponse:
        # Do not leak server filesystem paths or database implementation details.
        return JSONResponse(
            {'detail': 'Project store is unavailable.'}, status_code=503
        )

    @application.get('/api/projects')
    def list_projects() -> dict[str, Any]:
        return {
            'projects': [asdict(item) for item in required_store().list_projects()]
        }

    @application.post('/api/projects', status_code=201)
    def create_project(request: CreateProject) -> dict[str, Any]:
        return (
            required_store()
            .create(
                request.document,
                project_id=request.project_id,
                message=request.message,
            )
            .as_json()
        )

    @application.get('/api/projects/{project_id}')
    def head(project_id: ProjectPath) -> dict[str, Any]:
        return required_store().read(project_id).as_json()

    @application.get('/api/projects/{project_id}/history')
    def history(project_id: ProjectPath) -> dict[str, Any]:
        return {
            'project_id': project_id,
            'revisions': [
                asdict(item) for item in required_store().history(project_id)
            ],
        }

    @application.get('/api/projects/{project_id}/revisions/{revision}')
    def revision(project_id: ProjectPath, revision: RevisionPath) -> dict[str, Any]:
        return required_store().read(project_id, revision=revision).as_json()

    @application.post('/api/projects/{project_id}/commit', status_code=201)
    def commit(project_id: ProjectPath, request: CommitProject) -> dict[str, Any]:
        return (
            required_store()
            .commit(
                project_id,
                request.document,
                expected_revision=request.expected_revision,
                expected_fingerprint=request.expected_fingerprint,
                message=request.message,
            )
            .as_json()
        )

    @application.post('/api/projects/{project_id}/revert', status_code=201)
    def revert(project_id: ProjectPath, request: RevertProject) -> dict[str, Any]:
        return (
            required_store()
            .revert(
                project_id,
                request.target_revision,
                expected_revision=request.expected_revision,
                expected_fingerprint=request.expected_fingerprint,
                message=request.message,
            )
            .as_json()
        )

    @application.get('/api/projects/{project_id}/diff')
    def diff(
        project_id: ProjectPath,
        before_revision: RevisionQuery,
        after_revision: RevisionQuery,
    ) -> dict[str, Any]:
        return required_store().diff(project_id, before_revision, after_revision)

    @application.post('/api/model-diff')
    def model_diff(request: DiffModels) -> dict[str, Any]:
        return diff_documents(request.before, request.after)
