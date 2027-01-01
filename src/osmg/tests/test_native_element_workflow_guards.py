"""Continuum workflow boundaries and independent static result identity."""

from __future__ import annotations

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from osmg.app.api import create_app
from osmg.app.bulk_api import ModelEditRequest, edit_model
from osmg.app.cli_errors import CommandError
from osmg.app.combination_cli import combine_request
from osmg.app.modal_workflow import ModalRunRequest, _select
from osmg.app.model_document import canonical_model_document, model_sha256
from osmg.app.result_validation import verify_complete_result
from osmg.app.schemas import AnalyzeRequest, AnalyzeResponse
from osmg.app.sequence_workflow import SequenceRunRequest
from osmg.tests.test_app_native_elements import _patch


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_unsupported_native_element_operations_fail_before_solving(
    kind: str,
) -> None:
    """Never silently drop surfaces or solids when running frame-only operations."""
    request = AnalyzeRequest.model_validate(_patch(kind))
    model = canonical_model_document(request)
    model['sequence_cases'] = [
        {'name': 'History', 'stages': [{'case_name': 'Axial', 'load_scale': 1.0}]}
    ]
    with pytest.raises(ValidationError, match='static-only'):
        SequenceRunRequest.model_validate(
            {'model': model, 'case_name': 'History', 'steps': [1]}
        )
    with pytest.raises(ValueError, match='static-only'):
        _select(
            ModalRunRequest.model_validate(
                {'model': model, 'kind': 'modal', 'case_name': 'Any'}
            )
        )
    with pytest.raises(CommandError, match='frame members only'):
        combine_request(
            request,
            assume_linear_elastic=True,
            solve_case=lambda _: pytest.fail(
                'Unsupported combination started a solver'
            ),
        )
    with pytest.raises(ValueError, match='frame-only models'):
        edit_model(
            ModelEditRequest.model_validate(
                {
                    'model': model,
                    'nodes': ['N0'],
                    'operation': {
                        'kind': 'replicate',
                        'offset': [2.0, 0.0, 0.0],
                        'count': 1,
                    },
                }
            )
        )


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_native_element_batch_and_result_identity(kind: str) -> None:
    """Isolated native cases keep opposite signed demand data and exact identities."""
    pytest.importorskip('openseespy.opensees')
    request = AnalyzeRequest.model_validate(_patch(kind))
    model = canonical_model_document(request)
    opposite = deepcopy(model['cases'][0])
    opposite['name'] = 'Opposite'
    for load in opposite['loads']:
        load['values'] = [-value for value in load['values']]
    model['cases'].append(opposite)
    with TestClient(create_app(), base_url='http://localhost:8765') as client:
        response = client.post(
            '/api/analyze-batch',
            json={
                'model': model,
                'case_names': ['Axial', 'Opposite'],
                'steps': 2,
                'jobs': 2,
            },
        )
    assert response.status_code == 200, response.text
    output = response.json()
    assert output['status'] == 'succeeded'
    assert output['model_sha256'] == model_sha256(model)
    first, second = output['cases']
    assert first['run_id'] != second['run_id']
    assert first['input_sha256'] != second['input_sha256']
    first_step = first['result']['steps'][-1]
    second_step = second['result']['steps'][-1]
    for node in model['nodes']:
        name = node['name']
        assert first_step['displacements'][name][2] == pytest.approx(
            -second_step['displacements'][name][2], abs=1e-10
        )
        assert first_step['element_nodal_actions']['Panel'][name][
            2
        ] == pytest.approx(
            -second_step['element_nodal_actions']['Panel'][name][2], abs=1e-10
        )
    actual_request = AnalyzeRequest.model_validate(
        {**model, 'case_name': 'Axial', 'steps': 2}
    )
    verified = AnalyzeResponse.model_validate(first['result'])
    verify_complete_result(actual_request, verified)
    bad = deepcopy(first['result'])
    bad['steps'][0]['element_nodal_actions']['Panel'].pop('N0')
    with pytest.raises(ValueError, match='named response vectors'):
        verify_complete_result(actual_request, AnalyzeResponse.model_validate(bad))

    field = 'shell_point_responses' if kind == 'shell' else 'brick_point_responses'
    quantity = 'resultants' if kind == 'shell' else 'stresses'
    for p1, p2 in zip(
        first_step[field]['Panel'], second_step[field]['Panel'], strict=True
    ):
        assert p1['point'] == p2['point']
        assert p1[quantity] == pytest.approx(
            [-value for value in p2[quantity]], abs=1e-10
        )
    for invalid in ('missing', 'reordered', 'wrong element'):
        bad = deepcopy(first['result'])
        points = bad['steps'][0][field]
        if invalid == 'missing':
            points.clear()
        elif invalid == 'reordered':
            points['Panel'].reverse()
        else:
            points['Bad name'] = points.pop('Panel')
        with pytest.raises(ValueError, match='named response vectors'):
            verify_complete_result(
                actual_request, AnalyzeResponse.model_validate(bad)
            )
