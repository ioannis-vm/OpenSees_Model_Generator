"""Native topology remains immutable through explicit nodal bulk assignments."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from osmg.app.api import create_app
from osmg.app.bulk_api import ModelEditRequest, edit_model
from osmg.app.native_mesh import NativeMeshRequest, create_native_mesh
from osmg.tests.test_native_mesh import _request


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_mesh_bulk_restraints_pattern_loads_and_equilibrium(kind: str) -> None:
    """Both mesh types support nodal load edits and correct native reaction sum."""
    pytest.importorskip('openseespy.opensees')
    raw = _request(kind)
    raw['model']['load_patterns'] = [{'name': 'P'}]
    raw['model']['cases'] = [{'name': 'Axial', 'pattern_factors': {'P': 2.0}}]
    generated = create_native_mesh(NativeMeshRequest.model_validate(raw))
    model = generated.model.model_dump(mode='json')
    bottom = [n['name'] for n in model['nodes'] if n['coordinates'][2] == 0]
    top = [n['name'] for n in model['nodes'] if n['coordinates'][2] == 2]
    above = [n['name'] for n in model['nodes'] if n['coordinates'][2] > 0]
    rotations = [True] * 3 if kind == 'shell' else []
    moment = [0.0] * 3 if kind == 'shell' else []

    def assign(
        client: TestClient,
        document: dict[str, Any],
        nodes: list[str],
        operation: dict[str, Any],
    ) -> dict[str, Any]:
        response = client.post(
            '/api/model-edit',
            json={
                'model': document,
                'nodes': nodes,
                'operation': {'kind': 'assign', **operation},
            },
        )
        assert response.status_code == 200, response.text
        result = response.json()
        assert set(result['selected_nodes']) == set(nodes)
        assert not result['selected_members']
        return result['model']

    with TestClient(create_app(), base_url='http://localhost:8765') as client:
        restrained = assign(
            client, model, bottom, {'support_dofs': [True] * 3 + rotations}
        )
        restrained = assign(
            client,
            restrained,
            above,
            {'support_dofs': [True, True, False, *rotations]},
        )
        assert len(restrained['supports']) == len(model['nodes'])
        loaded = restrained
        for mode, value in [('add', 1.0), ('replace', -2.0), ('add', 0.5)]:
            loaded = assign(
                client,
                loaded,
                top,
                {
                    'nodal_load': {
                        'pattern': 'P',
                        'mode': mode,
                        'values': [0.0, 0.0, value, *moment],
                    }
                },
            )
        assert len(loaded['load_patterns'][0]['loads']) == 2 * len(top)
        assert loaded['cases'][0]['pattern_factors'] == {'P': 2.0}
        assert not model['supports']
        assert not model['load_patterns'][0]['loads']
        assert loaded['shells'] == model['shells']
        assert loaded['bricks'] == model['bricks']
        assert loaded['nodes'] == model['nodes']
        response = client.post(
            '/api/analyze', json={**loaded, 'case_name': 'Axial', 'steps': 1}
        )
        assert response.status_code == 200, response.text
        step = response.json()['steps'][-1]
        assert sum(v[2] for v in step['reactions'].values()) == pytest.approx(
            3.0 * len(top), abs=1e-9
        )
        assert all(step['displacements'][n][2] < 0 for n in top)


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_native_element_names_and_replication_rejected(kind: str) -> None:
    """Never treat a selected shell/brick as a frame member or discard its topology."""
    model = create_native_mesh(
        NativeMeshRequest.model_validate(_request(kind))
    ).model
    native_name = (model.shells or model.bricks)[0].name
    with pytest.raises(ValueError, match='unknown member'):
        edit_model(
            ModelEditRequest.model_validate(
                {
                    'model': model,
                    'members': [native_name],
                    'operation': {'kind': 'assign', 'section': 'P'},
                }
            )
        )
    with pytest.raises(ValueError, match='frame-only models'):
        edit_model(
            ModelEditRequest.model_validate(
                {
                    'model': model,
                    'nodes': [model.nodes[0].name],
                    'operation': {
                        'kind': 'replicate',
                        'offset': [10.0, 0.0, 0.0],
                        'count': 1,
                    },
                }
            )
        )
