"""Verify local catalog endpoints, exact conversion and strict validation."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from osmg.app.catalog_api import register_catalog_routes
from osmg.app.section_catalog import elastic_section, list_shapes

app = FastAPI()
register_catalog_routes(app)
client = TestClient(app)


def test_catalog_preview() -> None:
    """Listing and conversion use exactly the existing local catalog."""
    listing = client.get('/api/section-catalog').json()
    assert listing['shapes'] == list(list_shapes())
    request = {
        'shape': 'W14X90',
        'name': 'Beam',
        'units': 'N-m',
        'e_mod': 200e9,
        'g_mod': 77e9,
        'major_axis': 'local_y',
    }
    response = client.post('/api/section-catalog/preview', json=request)
    assert response.status_code == 200
    result = response.json()
    assert result['shape'] == 'W14X90'
    expected = elastic_section(
        'W14X90',
        units='N-m',
        e_mod=200e9,
        g_mod=77e9,
        major_axis='local_y',
        name='Beam',
    ).model_dump(mode='json')
    assert result['section'] == expected
    for field, invalid in [
        ('shape', 'W99X999'),
        ('units', 'metric'),
        ('name', ''),
        ('e_mod', 0),
        ('g_mod', -1),
        ('major_axis', 'automatic'),
    ]:
        rejected = client.post(
            '/api/section-catalog/preview', json={**request, field: invalid}
        )
        assert rejected.status_code == 422
