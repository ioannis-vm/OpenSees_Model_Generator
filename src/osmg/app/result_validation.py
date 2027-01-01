"""Shared checks that a native static result belongs to a complete request."""

from __future__ import annotations

import math

from osmg.app.schemas import AnalyzeRequest, AnalyzeResponse, analyze_input_sha256


def verify_complete_result(request: AnalyzeRequest, result: AnalyzeResponse) -> None:
    """
    Verify execution identity, unit convention and full-load completion.

    Raises:
        ValueError: Native response does not correspond to a completed request.
    """
    provenance = result.provenance
    if (
        result.case_name != request.case_name
        or result.unit_system != request.units
        or len(result.steps) != request.steps
        or provenance is None
    ):
        msg = 'Solver result does not match the requested completed analysis.'
        raise ValueError(msg)
    if (
        provenance.input_sha256 != analyze_input_sha256(request)
        or provenance.completed_steps != request.steps
        or provenance.unit_system != request.units
        or provenance.status != 'succeeded'
        or not math.isclose(
            provenance.final_load_factor, 1.0, abs_tol=1e-8, rel_tol=0.0
        )
    ):
        msg = 'Solver result does not match the requested completed analysis.'
        raise ValueError(msg)
