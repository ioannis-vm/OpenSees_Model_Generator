"""Loopback-only FastAPI application with bounded JSON endpoints."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from osmg.app.batch_api import (
    AnalyzeBatchRequest,
    AnalyzeBatchResponse,
    analyze_batch,
)
from osmg.app.building_api import register_building_routes
from osmg.app.bulk_api import register_bulk_routes
from osmg.app.catalog_api import register_catalog_routes
from osmg.app.member_demands import (
    MemberDemandRequest,
    MemberDemandResponse,
    derive_member_demands,
)
from osmg.app.modal_api import register_modal_routes
from osmg.app.native_mesh import register_native_mesh_routes
from osmg.app.project_api import register_project_routes
from osmg.app.project_store import ProjectStore
from osmg.app.result_validation import verify_complete_result
from osmg.app.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    canonical_analyze_input_json,
)
from osmg.app.sequence_api import register_sequence_routes

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 2 * 1024 * 1024
SOLVE_TIMEOUT_SECONDS = 90
_WORKERS = BoundedSemaphore(2)
_LOCAL_HOSTS = {'localhost', '127.0.0.1'}


def _local_origin(origin: str) -> bool:
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    return (
        parsed.scheme in {'http', 'https'}
        and parsed.hostname in _LOCAL_HOSTS
        and parsed.username is None
        and parsed.password is None
        and not parsed.path
        and not parsed.query
        and not parsed.fragment
    )


class LocalJsonMiddleware:
    """Reject remote API origins and oversized/non-JSON API writes."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the application."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:  # noqa: C901
        """Bound request bytes before FastAPI parses the JSON body."""
        if scope['type'] != 'http' or not scope['path'].startswith('/api/'):
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get('headers', []))
        origin = headers.get(b'origin')
        if origin is not None and not _local_origin(origin.decode('latin1')):
            await JSONResponse(
                {'detail': 'Only local browser origins are allowed.'},
                status_code=403,
            )(scope, receive, send)
            return
        if scope['method'] not in {'POST', 'PUT', 'PATCH', 'DELETE'}:
            await self.app(scope, receive, send)
            return
        content_type = (
            headers.get(b'content-type', b'').split(b';')[0].strip().lower()
        )
        if content_type != b'application/json':
            await JSONResponse(
                {'detail': 'Send an application/json request body.'}, status_code=415
            )(scope, receive, send)
            return

        body = bytearray()
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            chunk = message.get('body', b'')
            if len(body) + len(chunk) > MAX_BODY_BYTES:
                await JSONResponse(
                    {'detail': 'Model JSON exceeds the 2 MiB request limit.'},
                    status_code=413,
                )(scope, receive, send)
                return
            body.extend(chunk)
            if not message.get('more_body', False):
                break
        consumed = False

        async def replay() -> Message:
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {'type': 'http.request', 'body': bytes(body), 'more_body': False}

        await self.app(scope, replay, send)


def _solve(request: AnalyzeRequest) -> AnalyzeResponse:
    """Run one model in its own process and temporary result directory.

    Raises:
        HTTPException: The analysis is busy, failed, timed out or has no results.
    """
    if not _WORKERS.acquire(blocking=False):
        raise HTTPException(
            status_code=429, detail='Analysis workers are busy. Try again shortly.'
        )
    try:
        with tempfile.TemporaryDirectory(prefix='osmg-solve-') as temporary:
            root = Path(temporary)
            input_file, output_file = root / 'model.json', root / 'result.json'
            input_file.write_text(
                canonical_analyze_input_json(request), encoding='utf-8'
            )
            try:
                # All command arguments are fixed code or private temporary
                # paths; no request data is interpreted as a shell argument.
                process = subprocess.run(  # noqa: S603
                    [
                        sys.executable,
                        '-m',
                        'osmg.app.worker',
                        str(input_file),
                        str(output_file),
                    ],
                    check=False,
                    shell=False,
                    capture_output=True,
                    timeout=SOLVE_TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired as exc:
                raise HTTPException(
                    status_code=400,
                    detail='Analysis timed out. Use a smaller model or fewer steps.',
                ) from exc
            if not output_file.is_file():
                raise HTTPException(
                    status_code=400,
                    detail='Solver process did not produce a result. Check the OpenSees installation and model stability.',
                )
            try:
                payload = json.loads(output_file.read_text(encoding='utf-8'))
                if 'error' in payload:
                    raise HTTPException(
                        status_code=400, detail=str(payload['error'])
                    )
                if process.returncode != 0:
                    raise HTTPException(
                        status_code=400, detail='Solver process failed.'
                    )
                result = AnalyzeResponse.model_validate(payload['result'])
                verify_complete_result(request, result)
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(
                    status_code=500, detail='Solver returned an invalid result.'
                ) from exc
            else:
                return result
    finally:
        _WORKERS.release()


def create_app(
    ui_directory: Path | None = None, *, project_store: Path | None = None
) -> FastAPI:
    """Create the API, optionally mounting a built UI on the same local origin.

    Raises:
        ValueError: The chosen frontend directory does not contain index.html.
    """
    store = ProjectStore(project_store) if project_store is not None else None
    application = FastAPI(title='OSMG Workbench API')
    application.add_middleware(LocalJsonMiddleware)
    application.add_middleware(
        TrustedHostMiddleware, allowed_hosts=sorted(_LOCAL_HOSTS)
    )

    @application.exception_handler(RequestValidationError)
    def validation_error(
        _request: Request, exception: RequestValidationError
    ) -> JSONResponse:
        # Do not echo user data or unserializable nonfinite input in errors.
        details = [
            {key: error[key] for key in ('loc', 'type', 'msg')}
            for error in exception.errors()
        ]
        return JSONResponse({'detail': details}, status_code=422)

    @application.get('/api/health')
    def health() -> dict[str, str]:
        return {
            'status': 'ok',
            'project_store': 'enabled' if store is not None else 'disabled',
        }

    @application.post('/api/analyze', response_model=AnalyzeResponse)
    def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
        return _solve(request)

    @application.post('/api/analyze-batch', response_model=AnalyzeBatchResponse)
    def run_batch(request: AnalyzeBatchRequest) -> AnalyzeBatchResponse:
        return analyze_batch(request, _solve)

    @application.post('/api/member-demands', response_model=MemberDemandResponse)
    def member_demands(request: MemberDemandRequest) -> MemberDemandResponse:
        try:
            return derive_member_demands(request)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    register_building_routes(application)
    register_bulk_routes(application)
    register_catalog_routes(application)
    register_native_mesh_routes(application)
    register_project_routes(application, store)
    register_sequence_routes(application, _WORKERS)
    register_modal_routes(application, _WORKERS)

    if ui_directory is not None:
        if not (ui_directory / 'index.html').is_file():
            msg = 'The frontend directory must contain a built index.html.'
            raise ValueError(msg)
        application.mount(
            '/', StaticFiles(directory=ui_directory, html=True), name='ui'
        )
    return application


app = create_app()
