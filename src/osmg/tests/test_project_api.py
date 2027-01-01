"""Real local-store HTTP operations, including cross-request CAS conflicts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    pytest.importorskip('fastapi')
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    return module.TestClient(
        api.create_app(project_store=tmp_path / 'projects.sqlite'),
        base_url='http://localhost:8765',
    )


@pytest.fixture
def draft() -> dict[str, Any]:
    return {'name': 'Draft', 'dimensionality': '2D Frame', 'units': 'kN, m, s'}


def _new_project(client: TestClient, draft: dict[str, Any]) -> dict[str, Any]:
    response = client.post(
        '/api/projects',
        json={'document': draft, 'message': 'Start', 'project_id': 'frame'},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _expected(snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        'expected_revision': snapshot['revision'],
        'expected_fingerprint': snapshot['fingerprint'],
    }


def test_project_revision_workflow(
    client: TestClient, draft: dict[str, Any]
) -> None:
    assert client.get('/api/health').json() == {
        'status': 'ok',
        'project_store': 'enabled',
    }
    assert client.get('/api/projects').json() == {'projects': []}
    first = _new_project(client, draft)
    assert first['revision'] == 1
    assert first['document']['nodes'] == []
    assert 'case_name' not in first['document']
    assert 'steps' not in first['document']
    assert 'results' not in first['document']
    assert (
        client.post(
            '/api/projects',
            json={'project_id': 'frame', 'document': draft, 'message': 'Duplicate'},
        ).status_code
        == 409
    )
    changed = {**draft, 'nodes': [{'name': 'Base', 'coordinates': [0, 0]}]}
    second_response = client.post(
        '/api/projects/frame/commit',
        json={**_expected(first), 'document': changed, 'message': 'Add node'},
    )
    assert second_response.status_code == 201, second_response.text
    second = second_response.json()
    assert second['revision'] == 2
    assert first['fingerprint'] != second['fingerprint']
    assert second['parent_fingerprint'] == first['fingerprint']
    assert client.get('/api/projects/frame').json() == second
    assert client.get('/api/projects/frame/revisions/1').json() == first
    project_list = client.get('/api/projects').json()['projects']
    assert len(project_list) == 1
    assert project_list[0]['revision'] == 2
    assert 'document' not in project_list[0]
    diff = client.get('/api/projects/frame/diff?before_revision=1&after_revision=2')
    assert diff.status_code == 200, diff.text
    standalone = client.post(
        '/api/model-diff', json={'before': draft, 'after': changed}
    )
    assert standalone.status_code == 200
    assert diff.json() == {
        'project_id': 'frame',
        'before_revision': 1,
        'after_revision': 2,
        **standalone.json(),
    }
    reverted_response = client.post(
        '/api/projects/frame/revert',
        json={**_expected(second), 'target_revision': 1, 'message': 'Undo'},
    )
    assert reverted_response.status_code == 201, reverted_response.text
    reverted = reverted_response.json()
    assert reverted['revision'] == 3
    assert reverted['fingerprint'] == first['fingerprint']
    assert reverted['document'] == first['document']
    assert reverted['parent_fingerprint'] == second['fingerprint']
    assert reverted['reverted_from_revision'] == 1
    assert client.get('/api/projects/frame/revisions/2').json() == second
    history = client.get('/api/projects/frame/history').json()['revisions']
    assert [row['revision'] for row in history] == [1, 2, 3]
    assert all('document' not in row for row in history)


def test_simultaneous_writers_no_silent_overwrite(
    client: TestClient, draft: dict[str, Any]
) -> None:
    first = _new_project(client, draft)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                client.post,
                '/api/projects/frame/commit',
                json={
                    **_expected(first),
                    'message': f'Writer {i}',
                    'document': {**draft, 'name': f'Writer {i}'},
                },
            )
            for i in range(2)
        ]
        responses = [future.result() for future in futures]
    assert sorted(response.status_code for response in responses) == [201, 409]
    winner = next(
        response.json() for response in responses if response.status_code == 201
    )
    loser = next(
        response.json()['detail']
        for response in responses
        if response.status_code == 409
    )
    assert loser['kind'] == 'revision_conflict'
    assert loser['current_revision'] == winner['revision'] == 2
    assert loser['current_fingerprint'] == winner['fingerprint']
    assert loser['expected_revision'] == 1
    assert loser['expected_fingerprint'] == first['fingerprint']
    assert client.get('/api/projects/frame').json() == winner
    assert len(client.get('/api/projects/frame/history').json()['revisions']) == 2
    stale_revert = client.post(
        '/api/projects/frame/revert',
        json={**_expected(first), 'target_revision': 1, 'message': 'Stale revert'},
    )
    assert stale_revert.status_code == 409
    bad_hash = client.post(
        '/api/projects/frame/commit',
        json={
            **_expected(winner),
            'expected_fingerprint': '0' * 64,
            'message': 'Wrong hash',
            'document': draft,
        },
    )
    assert bad_hash.status_code == 409


def test_project_security_and_invalid_documents(
    client: TestClient, draft: dict[str, Any]
) -> None:
    body = {'document': draft, 'message': 'Start', 'project_id': 'frame'}
    assert (
        client.post(
            '/api/projects',
            json=body,
            headers={'Origin': 'https://external.example'},
        ).status_code
        == 403
    )
    assert (
        client.get(
            '/api/projects', headers={'Origin': 'https://external.example'}
        ).status_code
        == 403
    )
    assert (
        client.get('/api/projects', headers={'Host': 'external.example'}).status_code
        == 400
    )
    assert client.post('/api/projects', content='plain').status_code == 415
    assert (
        client.post(
            '/api/projects',
            content=b'x' * (2 * 1024 * 1024 + 1),
            headers={'Content-Type': 'application/json'},
        ).status_code
        == 413
    )
    for field, value in [('steps', 1), ('case_name', 'Gravity'), ('results', [])]:
        assert (
            client.post(
                '/api/projects', json={**body, 'document': {**draft, field: value}}
            ).status_code
            == 422
        )
    assert (
        client.post(
            '/api/projects', json={**body, 'database': 'elsewhere.sqlite'}
        ).status_code
        == 422
    )
    assert (
        client.post(
            '/api/projects', json={**body, 'project_id': '../other'}
        ).status_code
        == 422
    )
    assert (
        client.post('/api/projects', json={**body, 'message': '   '}).status_code
        == 422
    )
    assert client.get('/api/projects/missing').status_code == 404
    assert client.get('/api/projects/frame/revisions/0').status_code == 422
    assert (
        client.get(
            '/api/projects/frame/diff?before_revision=1&after_revision=-1'
        ).status_code
        == 422
    )
    assert client.get('/api/projects').json() == {'projects': []}
    assert (
        client.post(
            '/api/projects', json=body, headers={'Origin': 'http://localhost:5173'}
        ).status_code
        == 201
    )


def test_store_disabled_and_standalone_diff(draft: dict[str, Any]) -> None:
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    with module.TestClient(
        api.create_app(), base_url='http://localhost:8765'
    ) as client:
        assert client.get('/api/health').json()['project_store'] == 'disabled'
        assert client.get('/api/projects').status_code == 503
        assert (
            client.post(
                '/api/projects', json={'document': draft, 'message': 'Start'}
            ).status_code
            == 503
        )
        assert (
            client.post(
                '/api/model-diff', json={'before': draft, 'after': draft}
            ).status_code
            == 200
        )
