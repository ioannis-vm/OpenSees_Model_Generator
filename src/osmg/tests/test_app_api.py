"""Verify the local JSON backend using real separate OpenSees worker processes."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient


@pytest.fixture
def client() -> TestClient:
    """Create the loopback TestClient when the optional app is installed."""
    pytest.importorskip('fastapi')
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    return module.TestClient(api.create_app(), base_url='http://localhost:8765')


@pytest.fixture
def model() -> dict[str, Any]:
    """Small cantilever with two independent loads (kN, m)."""
    return {
        'name': 'Cantilever',
        'dimensionality': '2D Frame',
        'units': 'kN, m, s',
        'nodes': [
            {'name': 'Base', 'coordinates': [0.0, 0.0]},
            {'name': 'Tip', 'coordinates': [3.0, 0.0]},
        ],
        'sections': [
            {'name': 'S', 'e_mod': 200e6, 'area': 0.02, 'inertia': 8e-5},
        ],
        'beams': [
            {'name': 'Beam', 'start': 'Base', 'end': 'Tip', 'section': 'S'},
        ],
        'supports': [{'node': 'Base', 'dofs': [True, True, True]}],
        'cases': [
            {'name': 'Gravity', 'loads': [{'node': 'Tip', 'values': [0, -10, 0]}]},
            {'name': 'Wind', 'loads': [{'node': 'Tip', 'values': [2, 0, 0]}]},
        ],
        'case_name': 'Gravity',
        'steps': 3,
    }


def _assert_gravity_result(result: dict[str, Any]) -> None:
    assert result['case_name'] == 'Gravity'
    assert result['unit_system'] == 'kN, m, s'
    assert result['model']['nodes'] == [
        {'name': 'Base', 'coordinates': [0.0, 0.0]},
        {'name': 'Tip', 'coordinates': [3.0, 0.0]},
    ]
    assert result['model']['elements'] == [
        {'name': 'Beam', 'type': 'ElasticBeamColumn', 'nodes': ['Base', 'Tip']},
    ]
    expected = -10 * 3**3 / (3 * 200e6 * 8e-5)
    assert len(result['steps']) == 3
    for i, step in enumerate(result['steps'], 1):
        assert step['displacements']['Tip'][1] == pytest.approx(expected * i / 3)
        assert step['displacements']['Base'] == [0, 0, 0]
        assert step['reactions']['Base'][1] == pytest.approx(10 * i / 3)
        assert step['reactions']['Base'][2] == pytest.approx(30 * i / 3)


def test_real_static_solve_and_named_case_selection(
    client: TestClient, model: dict[str, Any]
) -> None:
    pytest.importorskip('openseespy.opensees')
    assert client.get('/api/health').json() == {'status': 'ok'}

    # Two simultaneous requests get independent subprocess domains. No shared
    # native OpenSees state or load-case results may affect the other solve.
    wind = {**model, 'case_name': 'Wind', 'steps': 2}
    with ThreadPoolExecutor(max_workers=2) as executor:
        gravity_future = executor.submit(client.post, '/api/analyze', json=model)
        wind_future = executor.submit(client.post, '/api/analyze', json=wind)
        gravity = gravity_future.result()
        lateral = wind_future.result()
    assert gravity.status_code == 200, gravity.text
    assert lateral.status_code == 200, lateral.text
    _assert_gravity_result(gravity.json())
    result = lateral.json()
    assert result['case_name'] == 'Wind'
    assert len(result['steps']) == 2
    end = result['steps'][-1]
    assert end['displacements']['Tip'][0] == pytest.approx(2 * 3 / (200e6 * 0.02))
    assert end['displacements']['Tip'][1] == pytest.approx(0.0)
    assert end['reactions']['Base'][0] == pytest.approx(-2.0)


@pytest.mark.parametrize(
    'edit',
    [
        {'steps': 0},
        {'steps': 101},
        {'case_name': 'Unknown'},
        {'dimensionality': '2D Truss'},
        {'supports': [{'node': 'Base', 'dofs': [True, False]}]},
        {'supports': [{'node': 'Base', 'dofs': [1, 1, 1]}]},
        {
            'beams': [
                {'name': 'B', 'start': 'Base', 'end': 'Missing', 'section': 'S'}
            ]
        },
        {'beams': [{'name': 'B', 'start': 'Base', 'end': 'Base', 'section': 'S'}]},
        {'sections': [{'name': 'S', 'e_mod': 200e6, 'area': -1, 'inertia': 8e-5}]},
        {'sections': [{'name': 'S', 'e_mod': '200e6', 'area': 1, 'inertia': 8e-5}]},
        {
            'nodes': [
                {'name': 'Tip', 'coordinates': [0, 0]},
                {'name': 'Tip', 'coordinates': [3, 0]},
            ]
        },
        {'cases': [{'name': '../escape', 'loads': []}], 'case_name': '../escape'},
        {'executable': 'not a structural input'},
    ],
)
def test_malformed_model_returns_422(
    client: TestClient, model: dict[str, Any], edit: dict[str, Any]
) -> None:
    response = client.post('/api/analyze', json={**model, **edit})
    assert response.status_code == 422, response.text
    assert isinstance(response.json()['detail'], list)
    assert response.json()['detail'][0]['msg']


def test_nonfinite_numbers_and_local_request_limits(
    client: TestClient, model: dict[str, Any]
) -> None:
    # A raw JSON number with a huge exponent is representable as infinity
    # in Python. Validation must return 422 rather than echoing this input.
    bad = json.dumps(model).replace('200000000.0', '1e999')
    response = client.post(
        '/api/analyze', content=bad, headers={'Content-Type': 'application/json'}
    )
    assert response.status_code == 422, response.text
    assert (
        client.post(
            '/api/analyze', json=model, headers={'Origin': 'https://example.com'}
        ).status_code
        == 403
    )
    assert (
        client.post(
            '/api/analyze', json=model, headers={'Host': 'example.com'}
        ).status_code
        == 400
    )
    assert client.post('/api/analyze', content='{}').status_code == 415
    assert (
        client.post(
            '/api/analyze',
            content=b' ' * (2 * 1024 * 1024 + 1),
            headers={'Content-Type': 'application/json'},
        ).status_code
        == 413
    )


def test_mechanism_does_not_report_success(
    client: TestClient, model: dict[str, Any]
) -> None:
    pytest.importorskip('openseespy.opensees')
    # A single fixed translation at the base leaves a rigid-body mechanism.
    model['supports'] = [{'node': 'Base', 'dofs': [True, False, False]}]
    response = client.post('/api/analyze', json=model)
    assert response.status_code == 400, response.text
    assert 'failed' in response.json()['detail'].lower()


def test_production_ui_and_health_routes(tmp_path: Path) -> None:
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    (tmp_path / 'index.html').write_text(
        '<html>OSMG test UI</html>', encoding='utf-8'
    )
    client = module.TestClient(
        api.create_app(tmp_path), base_url='http://127.0.0.1:8765'
    )
    assert 'OSMG test UI' in client.get('/').text
    assert client.get('/api/health').json() == {'status': 'ok'}


@pytest.mark.parametrize('reverse_member', [False, True])
def test_vertical_3d_frame_preserves_orientation(
    client: TestClient, *, reverse_member: bool
) -> None:
    pytest.importorskip('openseespy.opensees')
    # The section has different bending inertias to detect unintended axis
    # swaps. Global +X is local z for a vertical member at zero angle.
    start_end = ['Base', 'Tip']
    if reverse_member:
        start_end.reverse()
    request = {
        'name': 'Vertical column',
        'dimensionality': '3D Frame',
        'units': 'N-m',
        'nodes': [
            {'name': 'Base', 'coordinates': [0, 0, 0]},
            {'name': 'Tip', 'coordinates': [0, 0, 3]},
        ],
        'sections': [
            {
                'name': 'S',
                'e_mod': 200e9,
                'area': 0.02,
                'inertia': 4e-5,
                'i_y': 8e-5,
                'g_mod': 77e9,
                'j_mod': 8e-5,
            },
        ],
        'beams': [
            {'name': 'B', 'start': start_end[0], 'end': start_end[1], 'section': 'S'}
        ],
        'supports': [{'node': 'Base', 'dofs': [True] * 6}],
        'cases': [
            {
                'name': 'Wind',
                'loads': [{'node': 'Tip', 'values': [20000, 0, 0, 0, 0, 0]}],
            }
        ],
        'case_name': 'Wind',
        'steps': 4,
    }
    response = client.post('/api/analyze', json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['model']['elements'][0]['nodes'] == start_end
    final = result['steps'][-1]
    assert final['displacements']['Tip'][0] == pytest.approx(
        20000 * 3**3 / (3 * 200e9 * 8e-5)
    )
    assert final['displacements']['Tip'][1] == pytest.approx(0.0)
    assert final['reactions']['Base'][0] == pytest.approx(-20000.0)
    assert final['reactions']['Base'][4] == pytest.approx(-60000.0)
