"""Canonical model-only documents, independent of execution and results."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from osmg.app.schemas import ModelInput

_EXECUTION_FIELDS = {'case_name', 'steps'}


def canonical_model_document(
    document: ModelInput | dict[str, Any],
) -> dict[str, Any]:
    """Validate and normalize a native model, excluding execution selection.

    All named case definitions and assignments remain part of the model.
    Case selection and load-step count are transient execution parameters,
    never included in the model fingerprint or revision.

    ModelInput independently validates the stored model without requiring
    execution options or generating any analysis output.

    Raises:
        TypeError: The input is not a model document.
    """
    if isinstance(document, ModelInput):
        document = document.model_dump(mode='json')
    if not isinstance(document, dict):
        msg = 'Model document must be a JSON object.'
        raise TypeError(msg)
    model = {
        key: value for key, value in document.items() if key not in _EXECUTION_FIELDS
    }
    validated = ModelInput.model_validate(model)
    return validated.model_dump(mode='json')


def canonical_model_json(document: ModelInput | dict[str, Any]) -> str:
    """Return deterministic model-only JSON, retaining array order."""
    return json.dumps(
        canonical_model_document(document),
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def model_sha256(document: ModelInput | dict[str, Any]) -> str:
    """Hash the canonical model, not its selected case, step count or results."""
    return hashlib.sha256(canonical_model_json(document).encode('utf-8')).hexdigest()
