"""Test that template generation is the same canonical headless recipe."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from osmg.app.building import (
    BuildingInput,
    BuildingModelInput,
    building_frame,
    building_model,
)
from osmg.app.building_api import register_building_routes
from osmg.app.model_document import canonical_model_document
from osmg.tests.test_building_frame import _recipe


def test_template_matches_native_recipe() -> None:
    app = FastAPI()
    register_building_routes(app)
    legacy = _recipe()
    spec = {
        key: value
        for key, value in legacy.items()
        if key not in {'case_name', 'steps'}
    }
    with TestClient(app) as client:
        response = client.post('/api/building-template', json=spec)
        assert response.status_code == 200
        assert response.json() == canonical_model_document(
            building_frame(BuildingInput.model_validate(legacy))
        )
        assert 'steps' not in response.json()
        assert 'case_name' not in response.json()
        assert 'results' not in response.json()
        assert response.json()['reference_grids'] == [
            {'axis': 'X', 'lines': spec['x_grid']},
            {'axis': 'Y', 'lines': spec['y_grid']},
            {
                'axis': 'Z',
                'lines': [
                    {'name': level['name'], 'coordinate': level['elevation']}
                    for level in spec['levels']
                ],
            },
        ]
        assert response.json() == building_model(
            BuildingModelInput.model_validate(spec)
        ).model_dump(mode='json')
        assert client.post('/api/building-template', json=legacy).status_code == 422


def test_invalid_template_does_not_return_partial_model() -> None:
    app = FastAPI()
    register_building_routes(app)
    spec = {
        key: value
        for key, value in _recipe().items()
        if key not in {'case_name', 'steps'}
    }
    spec['x_grid'] = [{'name': 'A', 'coordinate': 0}] * 2
    with TestClient(app) as client:
        response = client.post('/api/building-template', json=spec)
        assert response.status_code == 422
        assert 'unique' in response.json()['detail']
        spec['base_dofs'] = [False] * 6
        assert client.post('/api/building-template', json=spec).status_code == 422


def test_model_recipe_cli() -> None:
    legacy = _recipe()
    spec = {
        key: value
        for key, value in legacy.items()
        if key not in {'case_name', 'steps'}
    }
    result = subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.building_cli', '-'],
        input=json.dumps(spec),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == canonical_model_document(
        building_frame(BuildingInput.model_validate(legacy))
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.building_cli', '-'],
        input=json.dumps(legacy),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert json.loads(result.stderr)['error']['kind'] == 'invalid_recipe'
