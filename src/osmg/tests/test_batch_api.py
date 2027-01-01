"""Loopback batch HTTP contract: actual native analysis, failures and limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

EXAMPLES = Path(__file__).resolve().parents[3] / 'examples'


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """Use a real local project store to check that analysis does not mutate it."""
    pytest.importorskip('fastapi')
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    return module.TestClient(
        api.create_app(project_store=tmp_path / 'models.sqlite'),
        base_url='http://localhost:8765',
    )


def _project(name: str = 'studio_cantilever.osmg.json') -> dict[str, Any]:
    return json.loads((EXAMPLES / name).read_text(encoding='utf-8'))['project']


def test_native_parallel_batch_and_revision_immutability(client: TestClient) -> None:
    """Select two reusable-pattern cases; compare distinct independent demands."""
    model = _project('studio_load_patterns.osmg.json')
    initial = client.post(
        '/api/projects',
        json={'project_id': 'frame', 'document': model, 'message': 'Initial frame'},
    )
    assert initial.status_code == 201, initial.text
    before = initial.json()
    response = client.post(
        '/api/analyze-batch',
        json={
            'model': model,
            'case_names': ['Concurrent', 'Wind'],
            'steps': 2,
            'jobs': 2,
        },
    )
    assert response.status_code == 200, response.text
    batch = response.json()
    assert batch['format'] == 'osmg-studio-case-batch'
    assert batch['version'] == 1
    assert batch['status'] == 'succeeded'
    assert batch['model_sha256'] == before['fingerprint']
    assert batch['requested'] == {
        'cases': ['Concurrent', 'Wind'],
        'steps': 2,
        'jobs': 2,
    }
    assert batch['succeeded_count'] == 2
    assert batch['failed_count'] == 0
    concurrent, wind = batch['cases']
    assert concurrent['case_name'] == 'Concurrent'
    assert wind['case_name'] == 'Wind'
    assert concurrent['status'] == wind['status'] == 'succeeded'
    assert concurrent['run_id'] != wind['run_id']
    assert concurrent['input_sha256'] != wind['input_sha256']
    for case in batch['cases']:
        native = case['result']
        assert native['provenance']['run_id'] == case['run_id']
        assert native['provenance']['input_sha256'] == case['input_sha256']
        assert native['provenance']['completed_steps'] == 2
        assert native['unit_system'] == 'N-m'
    wind_tip = wind['result']['steps'][-1]['displacements']['N2']
    simultaneous_tip = concurrent['result']['steps'][-1]['displacements']['N2']
    assert wind_tip[0] == pytest.approx(
        0.0225 + 1000.0 * 3.0**4 / (8.0 * 200e9 * 4e-5)
    )
    assert simultaneous_tip[0] == pytest.approx(0.5 * wind_tip[0])
    assert simultaneous_tip[1] == pytest.approx(-5.85e-6)
    assert client.get('/api/projects/frame').json() == before
    assert len(client.get('/api/projects/frame/history').json()['revisions']) == 1


def test_batch_partial_and_failed_native_outcomes(client: TestClient) -> None:
    """A real overflowing demand cannot masquerade as a complete case result."""
    model = _project()
    model['cases'].append(
        {'name': 'Extreme', 'loads': [{'node': 'N2', 'values': [1e308, 0, 0]}]}
    )
    response = client.post(
        '/api/analyze-batch',
        json={
            'model': model,
            'case_names': ['Extreme', 'WIND'],
            'steps': 1,
            'jobs': 2,
        },
    )
    assert response.status_code == 200, response.text
    batch = response.json()
    assert batch['status'] == 'partial'
    assert batch['succeeded_count'] == batch['failed_count'] == 1
    extreme, wind = batch['cases']
    assert extreme['status'] == 'failed'
    assert extreme['error']['kind'] == 'solve_failed'
    assert 'result' not in extreme
    assert wind['status'] == 'succeeded'
    assert wind['result']['steps'][-1]['displacements']['N2'][0] == pytest.approx(
        0.0225
    )

    failed = client.post(
        '/api/analyze-batch', json={'model': model, 'case_names': ['Extreme']}
    )
    assert failed.status_code == 200, failed.text
    assert failed.json()['status'] == 'failed'
    assert failed.json()['succeeded_count'] == 0
    assert failed.json()['failed_count'] == 1
    assert 'result' not in failed.json()['cases'][0]
    assert client.get('/api/projects').json() == {'projects': []}


def test_all_cases_is_explicit_and_ordered(client: TestClient) -> None:
    """All cases runs every exact named case in model order."""
    response = client.post(
        '/api/analyze-batch', json={'model': _project(), 'all_cases': True}
    )
    assert response.status_code == 200, response.text
    batch = response.json()
    assert batch['status'] == 'succeeded'
    assert batch['requested'] == {
        'cases': ['WIND', 'GRAVITY'],
        'steps': 1,
        'jobs': 1,
    }
    assert [case['case_name'] for case in batch['cases']] == ['WIND', 'GRAVITY']


@pytest.mark.parametrize(
    'options',
    [
        {},
        {'case_names': []},
        {'case_names': ['WIND'], 'all_cases': True},
        {'case_names': ['UNKNOWN']},
        {'case_names': ['WIND', 'WIND']},
        {'case_names': ['WIND'], 'steps': 0},
        {'case_names': ['WIND'], 'jobs': 3},
        {'case_names': ['WIND'], 'jobs': True},
        {'case_names': ['WIND'], 'all_cases': 'false'},
    ],
)
def test_invalid_or_ambiguous_case_selection(
    client: TestClient, options: dict[str, Any]
) -> None:
    """Invalid execution inputs are 422 responses, not failed native batches."""
    response = client.post(
        '/api/analyze-batch', json={'model': _project(), **options}
    )
    assert response.status_code == 422, response.text
    assert 'detail' in response.json()
    assert 'cases' not in response.json()


def test_draft_and_execution_fields_in_model_rejected(client: TestClient) -> None:
    start = {'name': 'Draft', 'dimensionality': '2D Frame', 'units': 'N-m'}
    response = client.post(
        '/api/analyze-batch', json={'model': start, 'all_cases': True}
    )
    assert response.status_code == 422, response.text
    model = {**_project(), 'case_name': 'WIND', 'steps': 1}
    response = client.post(
        '/api/analyze-batch', json={'model': model, 'all_cases': True}
    )
    assert response.status_code == 422, response.text


def test_batch_middleware_applies_origin_and_body_limits(client: TestClient) -> None:
    assert (
        client.post(
            '/api/analyze-batch',
            json={'model': _project(), 'all_cases': True},
            headers={'Origin': 'https://external.example'},
        ).status_code
        == 403
    )
    assert client.post('/api/analyze-batch', content='{}').status_code == 415
    assert (
        client.post(
            '/api/analyze-batch',
            content=b' ' * (2 * 1024 * 1024 + 1),
            headers={'Content-Type': 'application/json'},
        ).status_code
        == 413
    )
