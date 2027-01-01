"""Native modal endpoint coverage, including failure and provenance integrity."""

from __future__ import annotations

from copy import deepcopy
from threading import BoundedSemaphore
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from osmg.app import modal_api
from osmg.app.modal_workflow import ModalRunRequest, run_modal_workflow
from osmg.app.model_document import model_sha256
from osmg.app.schemas import ModelInput
from osmg.tests.test_modal_workflow import model  # noqa: F401


@pytest.fixture
def workers() -> BoundedSemaphore:
    return BoundedSemaphore(1)


@pytest.fixture
def client(workers: BoundedSemaphore) -> TestClient:
    app = FastAPI()
    modal_api.register_modal_routes(app, workers)
    return TestClient(app)


def test_native_modal_endpoint(client: TestClient, model: dict[str, Any]) -> None:  # noqa: F811
    pytest.importorskip('openseespy.opensees')
    response = client.post(
        '/api/modal-run',
        json={
            'model': model,
            'kind': 'modal',
            'case_name': 'Modes',
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert 'spectrum' not in result
    assert result['model_sha256'] == model_sha256(ModelInput.model_validate(model))
    eigenvalues, modes = np.linalg.eigh(
        50.0 * np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 1]])
    )
    for idx, mode in enumerate(result['modes']):
        assert mode['period'] == pytest.approx(2 * np.pi / np.sqrt(eigenvalues[idx]))
        assert mode['directions']['1']['effective_mass_fraction'] == pytest.approx(
            modes[:, idx].sum() ** 2 / 3
        )
        assert mode['directions']['2']['effective_mass_fraction'] is None
        phi = np.array([mode['eigenvector'][f'N{i}'][0] for i in range(1, 4)])
        assert abs(phi @ modes[:, idx] / np.linalg.norm(phi)) == pytest.approx(1.0)

    response = client.post(
        '/api/modal-run',
        json={
            'model': model,
            'kind': 'spectrum',
            'case_name': 'RSX',
            'relative': [{'node_i': 'N1', 'node_j': 'N2', 'dof': 1}],
        },
    )
    assert response.status_code == 200, response.text
    spectrum_result = response.json()
    assert spectrum_result['run_id'] != result['run_id']
    assert spectrum_result['input_sha256'] != result['input_sha256']
    assert spectrum_result['model_sha256'] == result['model_sha256']
    expected = modes[:, :2] * modes[:, :2].sum(axis=0) * 4.0 / eigenvalues[:2]
    spectrum = spectrum_result['spectrum']
    assert spectrum['method'] == 'SRSS'
    np.testing.assert_allclose(
        [spectrum['srss_displacements'][f'N{i}'][0] for i in range(1, 4)],
        np.linalg.norm(expected, axis=1),
    )
    assert spectrum['srss_relative_displacements'][0]['value'] == pytest.approx(
        np.linalg.norm(expected[1] - expected[0])
    )


def test_invalid_requests_and_worker_budget(
    client: TestClient,
    model: dict[str, Any],  # noqa: F811
    workers: BoundedSemaphore,
) -> None:
    source = {'model': model, 'kind': 'modal', 'case_name': 'Modes'}
    assert (
        client.post(
            '/api/modal-run', json={**source, 'case_name': 'unknown'}
        ).status_code
        == 422
    )
    assert (
        client.post(
            '/api/modal-run', json={**source, 'unexpected': True}
        ).status_code
        == 422
    )
    assert (
        client.post(
            '/api/modal-run',
            json={
                **source,
                'relative': [{'node_i': 'N1', 'node_j': 'N2', 'dof': 1}],
            },
        ).status_code
        == 422
    )
    nonlinear = deepcopy(model)
    nonlinear['beams'][0]['transf_type'] = 'PDelta'
    assert (
        client.post(
            '/api/modal-run', json={**source, 'model': nonlinear}
        ).status_code
        == 422
    )
    with workers:
        assert client.post('/api/modal-run', json=source).status_code == 429


def test_worker_failure_and_malformed_provenance(
    client: TestClient,
    model: dict[str, Any],  # noqa: F811
    workers: BoundedSemaphore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = {'model': model, 'kind': 'modal', 'case_name': 'Modes'}

    def fail(_request: ModalRunRequest) -> None:
        msg = 'Native failure'
        raise RuntimeError(msg)

    monkeypatch.setattr(modal_api, 'run_modal_workflow', fail)
    response = client.post('/api/modal-run', json=source)
    assert response.status_code == 400
    assert set(response.json()) == {'detail'}
    assert workers.acquire(blocking=False)
    workers.release()

    pytest.importorskip('openseespy.opensees')
    payload = run_modal_workflow(ModalRunRequest.model_validate(source))
    wrong = deepcopy(payload)
    wrong['model_sha256'] = '0' * 64
    monkeypatch.setattr(modal_api, 'run_modal_workflow', lambda _request: wrong)
    response = client.post('/api/modal-run', json=source)
    assert response.status_code == 500
    assert set(response.json()) == {'detail'}

    wrong = deepcopy(payload)
    wrong['modes'][0]['eigenvector'].pop('N1')
    assert client.post('/api/modal-run', json=source).status_code == 500
    wrong = deepcopy(payload)
    wrong['modes'][0]['period'] = -1
    assert client.post('/api/modal-run', json=source).status_code == 500
    monkeypatch.setattr(modal_api, 'run_modal_workflow', lambda _request: payload)
    assert client.post('/api/modal-run', json=source).status_code == 200
