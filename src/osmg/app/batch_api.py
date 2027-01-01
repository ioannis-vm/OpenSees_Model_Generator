"""Bounded local batch analysis API; share the headless native case runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Self

from fastapi import HTTPException, status
from pydantic import Field, ValidationError, model_validator

from osmg.app.case_batch_cli import MAX_JOBS, run_cases
from osmg.app.cli_errors import EXIT_SOLVER, CommandError
from osmg.app.schemas import (
    MAX_CASES,
    MAX_STEPS,
    AnalyzeRequest,
    AnalyzeResponse,
    JsonModel,
    ModelInput,
    Name,
)

if TYPE_CHECKING:
    from collections.abc import Callable


class AnalyzeBatchRequest(JsonModel):
    """A model-only definition and an explicit set of independent static runs."""

    model: ModelInput
    case_names: list[Name] = Field(default_factory=list, max_length=MAX_CASES)
    all_cases: bool = False
    steps: int = Field(default=1, ge=1, le=MAX_STEPS)
    jobs: int = Field(default=1, ge=1, le=MAX_JOBS)

    @model_validator(mode='after')
    def validate_selection(self) -> Self:
        """
        Require an explicit selection of named cases or all cases.

        Raises:
            ValueError: No cases selected, or both modes specified.
        """
        if self.all_cases == bool(self.case_names):
            msg = 'Specify nonempty case_names or all_cases=true, not both.'
            raise ValueError(msg)
        return self


class BatchSelection(JsonModel):
    """Execution options requested for this batch."""

    cases: list[Name] = Field(min_length=1, max_length=MAX_CASES)
    steps: int = Field(ge=1, le=MAX_STEPS)
    jobs: int = Field(ge=1, le=MAX_JOBS)


class BatchCaseSuccess(JsonModel):
    """A complete, validated independent native result."""

    case_name: str
    input_sha256: str
    status: Literal['succeeded']
    run_id: str
    result: AnalyzeResponse


class BatchError(JsonModel):
    """A failed native case's diagnostic, without fabricated result data."""

    kind: str
    message: str


class BatchCaseFailure(JsonModel):
    """A selected case that did not return a complete result."""

    case_name: str
    input_sha256: str
    status: Literal['failed']
    error: BatchError


BatchCaseOutcome = Annotated[
    BatchCaseSuccess | BatchCaseFailure, Field(discriminator='status')
]


class AnalyzeBatchResponse(JsonModel):
    """Versioned headless/API batch envelope, ordered by request selection."""

    format: Literal['osmg-studio-case-batch']
    version: Literal[1]
    status: Literal['succeeded', 'partial', 'failed']
    model_sha256: str
    unit_system: str
    requested: BatchSelection
    succeeded_count: int = Field(ge=0, le=MAX_CASES)
    failed_count: int = Field(ge=0, le=MAX_CASES)
    cases: list[BatchCaseOutcome] = Field(min_length=1, max_length=MAX_CASES)


def analyze_batch(
    request: AnalyzeBatchRequest,
    native_solve: Callable[[AnalyzeRequest], AnalyzeResponse],
) -> AnalyzeBatchResponse:
    """
    Adapt the existing native API worker to the shared explicit case runner.

    A completed batch can contain failed cases, so all three aggregate statuses
    return the same response type. Invalid inputs fail before any worker is
    launched. The optional project store is not used.

    Raises:
        HTTPException: Invalid model/selection or a malformed native response.
    """

    def solve_case(case: AnalyzeRequest) -> AnalyzeResponse:
        try:
            return native_solve(case)
        except HTTPException as exc:
            kind = (
                'worker_busy'
                if exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS
                else 'solve_failed'
            )
            raise CommandError(
                kind=kind, message=str(exc.detail), status=EXIT_SOLVER
            ) from exc

    try:
        batch = run_cases(
            request.model.model_dump(mode='json'),
            names=request.case_names,
            all_cases=request.all_cases,
            steps=request.steps,
            jobs=request.jobs,
            solve_case=solve_case,
        )
    except ValidationError as exc:
        details = [
            {key: item[key] for key in ('loc', 'type', 'msg')}
            for item in exc.errors()
        ]
        raise HTTPException(status_code=422, detail=details) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        return AnalyzeBatchResponse.model_validate(batch)
    except ValidationError as exc:
        raise HTTPException(
            status_code=500, detail='Native batch produced an invalid response.'
        ) from exc
