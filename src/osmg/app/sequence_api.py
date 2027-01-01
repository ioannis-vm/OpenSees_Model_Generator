"""Bounded API adapter for the isolated retained-state sequence workflow."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import HTTPException

from osmg.app.sequence_workflow import SequenceRunRequest, run_sequence_workflow

if TYPE_CHECKING:
    from threading import BoundedSemaphore

    from fastapi import FastAPI


def register_sequence_routes(
    application: FastAPI, workers: BoundedSemaphore
) -> None:
    """Register sequence analysis with the shared native worker limit."""

    @application.post('/api/sequence-run')
    def sequence_run(request: SequenceRunRequest) -> dict[str, Any]:
        """Return complete or partial native results without saving a revision.

        Raises:
            HTTPException: Worker busy or execution could not return a result.
        """
        if not workers.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail='Analysis workers are busy. Try again shortly.',
            )
        try:
            return run_sequence_workflow(request)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            workers.release()
