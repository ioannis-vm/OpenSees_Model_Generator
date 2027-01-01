"""Check actual native UDL output against derived analytic section-force curves."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


@pytest.fixture(scope='module')
def native_source() -> tuple[TestClient, dict[str, Any]]:
    pytest.importorskip('openseespy.opensees')
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    client = module.TestClient(api.create_app(), base_url='http://localhost:8765')
    request = {
        'name': 'Simple supported beam',
        'dimensionality': '2D Frame',
        'units': 'kN, m, s',
        'nodes': [
            {'name': 'i', 'coordinates': [0, 0]},
            {'name': 'j', 'coordinates': [3, 0]},
        ],
        'sections': [{'name': 'S', 'e_mod': 200e6, 'area': 0.02, 'inertia': 8e-5}],
        'beams': [{'name': 'B', 'start': 'i', 'end': 'j', 'section': 'S'}],
        'supports': [
            {'node': 'i', 'dofs': [True, True, False]},
            {'node': 'j', 'dofs': [False, True, False]},
        ],
        'cases': [
            {
                'name': 'Dead',
                'member_loads': [
                    {
                        'member': 'B',
                        'coordinate_system': 'global',
                        'values': [0, -1],
                    },
                    {
                        'member': 'B',
                        'coordinate_system': 'global',
                        'values': [0, -3],
                    },
                ],
            }
        ],
        'case_name': 'Dead',
        'steps': 2,
    }
    solved = client.post('/api/analyze', json=request)
    assert solved.status_code == 200, solved.text
    result = solved.json()
    return client, {
        'request': request,
        'provenance': result['provenance'],
        'member': 'B',
        'step_number': 1,
        'load_factor': 0.5,
        'end_actions': result['steps'][0]['member_forces']['B'],
        # Interior maximum must be identified even if unsampled.
        'stations': [0, 1],
    }


def test_native_uniform_section_extrema(
    native_source: tuple[TestClient, dict[str, Any]],
) -> None:
    from osmg.app.member_demands import (  # noqa: PLC0415
        MemberDemandRequest,
        derive_member_demands,
    )

    client, source = native_source
    response = client.post('/api/member-demands', json=source)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['method'] == 'derived_linear_uniform_member'
    assert result['run_id'] == source['provenance']['run_id']
    assert result['input_sha256'] == source['provenance']['input_sha256']
    assert result['unit_system'] == 'kN, m, s'
    assert result['step_number'] == 1
    assert result['load_factor'] == 0.5
    assert result['member_length'] == 3
    assert result['local_uniform_load'] == pytest.approx([0, -2])
    assert result['components'] == ['Fx', 'Fy', 'Mz']
    assert result['samples'][0]['actions']['Fy'] == pytest.approx(-3)
    assert result['samples'][1]['actions']['Fy'] == pytest.approx(3)
    assert result['samples'][0]['actions']['Mz'] == pytest.approx(0, abs=1e-7)
    assert result['samples'][1]['actions']['Mz'] == pytest.approx(0, abs=1e-7)
    assert result['extrema']['Mz']['max'] == pytest.approx(2.25)
    assert result['extrema']['Mz']['max_station'] == pytest.approx(0.5)
    assert result['extrema']['Mz']['max_distance'] == pytest.approx(1.5)
    native = derive_member_demands(MemberDemandRequest.model_validate(source))
    assert native.model_dump(mode='json') == result
    sampled = client.post(
        '/api/member-demands', json={**source, 'stations': [0.25, 0.5, 0.75]}
    ).json()
    assert sampled['samples'][1]['actions']['Mz'] == pytest.approx(2.25)


def test_reject_wrong_source_and_inconsistent_end_actions(
    native_source: tuple[TestClient, dict[str, Any]],
) -> None:
    client, source = native_source
    altered = deepcopy(source)
    altered['request']['sections'][0]['inertia'] *= 2
    assert client.post('/api/member-demands', json=altered).status_code == 400
    for key, value in [
        ('member', 'Unknown'),
        ('load_factor', 1.0),
        ('step_number', 2),
    ]:
        assert (
            client.post(
                '/api/member-demands', json={**source, key: value}
            ).status_code
            == 400
        )
    altered = deepcopy(source)
    altered['end_actions']['i']['Fy'] *= 2
    response = client.post('/api/member-demands', json=altered)
    assert response.status_code == 400, response.text
    altered = deepcopy(source)
    del altered['end_actions']['j']['Mz']
    assert client.post('/api/member-demands', json=altered).status_code == 400
    altered = deepcopy(source)
    altered['provenance']['analysis_settings']['integrator'] = [
        'DisplacementControl',
        0.5,
    ]
    assert client.post('/api/member-demands', json=altered).status_code == 400
    assert (
        client.post(
            '/api/member-demands', json={**source, 'stations': [-0.1]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            '/api/member-demands',
            json=source,
            headers={'Origin': 'https://invalid.example'},
        ).status_code
        == 403
    )
