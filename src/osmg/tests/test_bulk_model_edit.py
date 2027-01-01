"""Verify pure batch operations, topology, assignments and native equilibrium."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from osmg.app.bulk_api import ModelEditRequest, edit_model, register_bulk_routes
from osmg.app.model_document import model_sha256

if TYPE_CHECKING:
    from fastapi.testclient import TestClient


def _model() -> dict[str, Any]:
    path = (
        Path(__file__).resolve().parents[3] / 'examples/studio_cantilever.osmg.json'
    )
    return json.loads(path.read_text(encoding='utf-8'))['project']


@pytest.fixture
def client() -> TestClient:
    """Real routes plus native solver, without writing a store."""
    api = pytest.importorskip('osmg.app.api')
    module = pytest.importorskip('fastapi.testclient')
    app = api.create_app()
    # The root application integrates the registration. Keep this test
    # independent when the module is developed in isolation.
    if not any(
        getattr(route, 'path', '') == '/api/model-edit' for route in app.routes
    ):
        register_bulk_routes(app)
    return module.TestClient(app, base_url='http://localhost:8765')


def _request(**operation: object) -> ModelEditRequest:
    return ModelEditRequest(
        model=_model(),
        nodes=[],
        members=['B1'],
        operation={
            'kind': 'replicate',
            'offset': [5.0, 0.0],
            'count': 2,
            **operation,
        },
    )


def test_replicate_shared_endpoint_and_model_only() -> None:
    """Member endpoints copied once, original unchanged, no implicit assignments."""
    request = _request()
    before = model_sha256(request.model)
    response = edit_model(request)
    assert model_sha256(request.model) == before
    assert response.selected_nodes == ['N1.R1', 'N2.R1', 'N1.R2', 'N2.R2']
    assert response.selected_members == ['B1.R1', 'B1.R2']
    assert response.model.nodes[-1].coordinates == [10, 3]
    assert response.model.beams[-1].start == 'N1.R2'
    assert response.model.beams[-1].end == 'N2.R2'
    assert response.model.beams[-1].section == 'S1'
    assert response.model.supports == request.model.supports
    assert response.model.cases == request.model.cases
    assert response.model.mass_sources == request.model.mass_sources
    assert 'steps' not in response.model.model_dump()


def test_batch_assign_atomic_and_explicit_free() -> None:
    """Assign section and release explicit supports without changing any other objects."""
    model = _model()
    model['sections'].append({**model['sections'][0], 'name': 'S2'})
    request = ModelEditRequest(
        model=model,
        nodes=['N1'],
        members=['B1'],
        operation={
            'kind': 'assign',
            'section': 'S2',
            'support_dofs': [False, False, False],
        },
    )
    result = edit_model(request)
    assert result.model.beams[0].section == 'S2'
    assert result.model.supports == []
    assert request.model.beams[0].section == 'S1'
    assert len(request.model.supports) == 1
    assert result.model.cases == request.model.cases


@pytest.mark.parametrize(
    'operation',
    [
        {'offset': [0, 0]},
        {'offset': [0, 3]},
        {'offset': [0, 0, 1]},
        {'offset': [1e308, 0]},
    ],
)
def test_reject_merging_overflow_and_dimension(operation: dict[str, Any]) -> None:
    """No implicit welding or non-finite coordinates."""
    with pytest.raises(ValueError, match=r'Replication requires|Translated node'):
        edit_model(_request(**operation))


def test_replicated_cantilevers_native_equilibrium(client: TestClient) -> None:
    """Copied physical support and loads yield independent identical responses."""
    request = _request(count=1, copy_supports=True, copy_loads=True)
    response = client.post('/api/model-edit', json=request.model_dump(mode='json'))
    assert response.status_code == 200, response.text
    document = response.json()['model']
    solved = client.post(
        '/api/analyze',
        json={**document, 'case_name': 'WIND', 'steps': 1},
    )
    assert solved.status_code == 200, solved.text
    step = solved.json()['steps'][0]
    assert step['displacements']['N2'][0] == pytest.approx(0.0225)
    assert step['displacements']['N2.R1'] == pytest.approx(
        step['displacements']['N2']
    )
    assert step['reactions']['N1.R1'] == pytest.approx(step['reactions']['N1'])
    assert step['reactions']['N1'][0] == pytest.approx(-20000)


def test_spatial_connected_copies_and_opt_in_assignments() -> None:
    """Shared endpoints, unchanged global vectors and copied member orientation."""
    model = _model()
    model['dimensionality'] = '3D Frame'
    model['sections'][0].update(i_y=4e-5, g_mod=77e9, j_mod=8e-5)
    model['nodes'] = [
        {'name': 'A', 'coordinates': [0, 0, 0]},
        {'name': 'B', 'coordinates': [0, 0, 3]},
        {'name': 'C', 'coordinates': [4, 0, 3]},
    ]
    model['beams'] = [
        {'name': 'column', 'start': 'A', 'end': 'B', 'section': 'S1'},
        {'name': 'girder', 'start': 'B', 'end': 'C', 'section': 'S1', 'angle': 0.5},
    ]
    model['supports'] = [{'node': 'A', 'dofs': [True] * 6}]
    model['load_patterns'] = [
        {
            'name': 'DL',
            'loads': [{'node': 'B', 'values': [0, 0, -10, 0, 0, 0]}],
            'member_loads': [
                {
                    'member': 'girder',
                    'coordinate_system': 'global',
                    'values': [0, 0, -5],
                }
            ],
        },
    ]
    model['cases'] = [{'name': 'D', 'pattern_factors': {'DL': 1.2}}]
    model['mass_sources'] = [
        {'name': 'M', 'masses': [{'node': 'B', 'values': [1, 1, 1, 0, 0, 0]}]}
    ]
    model['modal_cases'] = [{'name': 'Mode', 'mass_source': 'M', 'num_modes': 1}]
    request = ModelEditRequest(
        model=model,
        nodes=['B'],
        members=['column', 'girder'],
        operation={
            'kind': 'replicate',
            'offset': [0, 5, 0],
            'count': 1,
            'copy_loads': True,
            'copy_supports': True,
            'copy_masses': True,
        },
    )
    response = edit_model(request)
    copied = response.model
    assert len(copied.nodes) == 6
    assert copied.beams[-2].end == copied.beams[-1].start == 'B.R1'
    assert copied.beams[-1].angle == 0.5
    assert copied.nodes[-2].coordinates == [0, 5, 3]
    assert copied.load_patterns[0].loads[-1].node == 'B.R1'
    assert copied.load_patterns[0].member_loads[-1].member == 'girder.R1'
    assert copied.cases[0].pattern_factors == {'DL': 1.2}
    assert copied.mass_sources[0].masses[-1].node == 'B.R1'
    assert len(request.model.nodes) == 3


@pytest.mark.parametrize(
    ('mode', 'records', 'force'), [('add', 2, 200.0), ('replace', 1, 400.0)]
)
def test_batch_pattern_nodal_load(
    client: TestClient,
    mode: str,
    records: int,
    force: float,
) -> None:
    """Signed per-node editing, no hidden factoring, native scaled equilibrium."""
    model = _model()
    model['load_patterns'] = [
        {'name': 'P', 'loads': [{'node': 'N2', 'values': [-100, 0, 0]}]},
    ]
    model['cases'] = [{'name': 'W', 'pattern_factors': {'P': 2}}]
    response = client.post(
        '/api/model-edit',
        json={
            'model': model,
            'nodes': ['N2'],
            'operation': {
                'kind': 'assign',
                'nodal_load': {'pattern': 'P', 'mode': mode, 'values': [200, 0, 0]},
            },
        },
    )
    assert response.status_code == 200, response.text
    document = response.json()['model']
    assert len(document['load_patterns'][0]['loads']) == records
    assert document['cases'][0]['pattern_factors'] == {'P': 2}
    assert document['load_patterns'][0]['loads'][-1]['values'] == [200, 0, 0]
    solved = client.post(
        '/api/analyze', json={**document, 'case_name': 'W', 'steps': 1}
    )
    assert solved.status_code == 200, solved.text
    assert solved.json()['steps'][0]['reactions']['N1'][0] == pytest.approx(-force)
