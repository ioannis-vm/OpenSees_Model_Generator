"""Native sequence model, revision and headless continuation regressions."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from osmg.app.model_document import model_sha256
from osmg.app.project_store import diff_documents
from osmg.app.schemas import ModelInput
from osmg.app.sequence_workflow import SequenceRunRequest, run_sequence_workflow

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def model() -> dict[str, Any]:
    return {
        'name': 'Column',
        'dimensionality': '2D Frame',
        'units': 'consistent',
        'nodes': [
            {'name': 'Base', 'coordinates': [0, 0]},
            {'name': 'Tip', 'coordinates': [0, 4]},
        ],
        'sections': [{'name': 'S', 'e_mod': 2000, 'area': 100, 'inertia': 2}],
        'beams': [
            {
                'name': 'Column',
                'start': 'Base',
                'end': 'Tip',
                'section': 'S',
                'transf_type': 'PDelta',
            }
        ],
        'supports': [{'node': 'Base', 'dofs': [True, True, True]}],
        'cases': [
            {'name': 'Gravity', 'loads': [{'node': 'Tip', 'values': [0, -40, 0]}]},
            {'name': 'Lateral', 'loads': [{'node': 'Tip', 'values': [1, 0, 0]}]},
        ],
        'sequence_cases': [
            {
                'name': 'Gravity then wind',
                'stages': [
                    {'case_name': 'Gravity', 'load_scale': 1.5},
                    {'case_name': 'Lateral', 'load_scale': -2},
                ],
            }
        ],
    }


def test_sequence_native_and_cli(model: dict[str, Any], tmp_path: Path) -> None:
    pytest.importorskip('openseespy.opensees')
    validated = ModelInput.model_validate(model)
    request = SequenceRunRequest(
        model=validated, case_name='Gravity then wind', steps=[3, 4]
    )
    result = run_sequence_workflow(request)
    assert result['status'] == 'succeeded'
    assert result['model_sha256'] == model_sha256(validated)
    gravity, lateral = result['stages']
    assert gravity['case_name'] == 'Gravity'
    assert lateral['held_cases'] == ['Gravity']
    assert gravity['completed_steps'] == 3
    assert lateral['completed_steps'] == 4
    assert gravity['samples'][-1]['displacements']['Tip'][1] == pytest.approx(
        -0.0012
    )
    # Lateral stage begins with all gravity held. Independently calculated
    # 2D PDelta stiffness for this cantilever is 3EI/L^3 - P/L.
    stiffness = 3 * 4000 / 4**3 - 60 / 4
    assert lateral['samples'][0]['displacements']['Tip'][0] == pytest.approx(
        -0.5 / stiffness
    )
    final = lateral['samples'][-1]
    assert final['load_factor'] == pytest.approx(1)
    assert final['displacements']['Tip'][0] == pytest.approx(-2 / stiffness)
    assert final['reactions']['Base'][:2] == pytest.approx([2, 60])
    assert set(final['member_end_actions']['Column']['i']) == {'Fx', 'Fy', 'Mz'}
    path = tmp_path / 'model.json'
    path.write_text(json.dumps(model), encoding='utf-8')
    process = subprocess.run(  # noqa: S603
        [
            sys.executable,
            '-m',
            'osmg.app.sequence_workflow',
            str(path),
            '--sequence',
            'Gravity then wind',
            '--steps',
            '1',
            '2',
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli = json.loads(process.stdout)
    assert cli['model_sha256'] == result['model_sha256']
    assert cli['input_sha256'] != result['input_sha256']
    assert cli['stages'][-1]['samples'][-1]['displacements']['Tip'][
        0
    ] == pytest.approx(-2 / stiffness)


def test_sequence_revision_and_validation(model: dict[str, Any]) -> None:
    changed = deepcopy(model)
    changed['sequence_cases'][0]['stages'].reverse()
    assert model_sha256(model) != model_sha256(changed)
    diff = diff_documents(model, changed)
    assert (
        'stages'
        in diff['collections']['sequence_cases']['changed']['Gravity then wind']
    )
    for steps in ([1], [0, 1], [1, 101], [1, True]):
        with pytest.raises(ValidationError):
            SequenceRunRequest(
                model=ModelInput.model_validate(model),
                case_name='Gravity then wind',
                steps=steps,
            )
    for field, value in [
        ('case_name', 'Unknown'),
        ('case_name', 'Lateral'),
        ('load_scale', 0),
    ]:
        bad = deepcopy(model)
        bad['sequence_cases'][0]['stages'][0][field] = value
        with pytest.raises(ValidationError):
            ModelInput.model_validate(bad)
    bad = deepcopy(model)
    bad['sequence_cases'][0]['name'] = 'Gravity'
    with pytest.raises(ValidationError):
        ModelInput.model_validate(bad)
    bad = deepcopy(model)
    bad['sequence_cases'][0]['stages'][0]['steps'] = 2
    with pytest.raises(ValidationError):
        ModelInput.model_validate(bad)


def test_sequence_partial_result_native(
    model: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.static_sequence import ops  # noqa: PLC0415
    from osmg.app.sequence_workflow import _execute_native  # noqa: PLC0415

    # A deterministic native nonconvergence signal after the successful first
    # stage and first lateral step; no later stage is attempted.
    model['cases'].append(
        {'name': 'Third', 'loads': [{'node': 'Tip', 'values': [0, -1, 0]}]}
    )
    model['sequence_cases'][0]['stages'].append(
        {'case_name': 'Third', 'load_scale': 1}
    )
    native_analyze = ops.analyze
    counter = 0

    def analyze(steps: int) -> int:
        nonlocal counter
        counter += 1
        if counter == 5:
            return -3
        return native_analyze(steps)

    monkeypatch.setattr(ops, 'analyze', analyze)
    result = _execute_native(
        SequenceRunRequest(
            model=ModelInput.model_validate(model),
            case_name='Gravity then wind',
            steps=[3, 4, 1],
        )
    )
    assert result['status'] == 'failed'
    gravity, wind, third = result['stages']
    assert gravity['status'] == 'succeeded'
    assert gravity['completed_steps'] == 3
    assert wind['status'] == 'failed'
    assert wind['completed_steps'] == 1
    assert wind['samples'][0]['load_factor'] == pytest.approx(0.25)
    assert 'did not converge' in wind['error']
    assert third['status'] == 'not_run'
    assert third['samples'] == []
    assert ops.getNodeTags() == []


def test_sequence_api_adapter(model: dict[str, Any]) -> None:
    pytest.importorskip('openseespy.opensees')
    from threading import BoundedSemaphore  # noqa: PLC0415

    from fastapi import FastAPI  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from osmg.app.sequence_api import register_sequence_routes  # noqa: PLC0415

    app = FastAPI()
    workers = BoundedSemaphore(1)
    register_sequence_routes(app, workers)
    client = TestClient(app)
    request = {'model': model, 'case_name': 'Gravity then wind', 'steps': [1, 2]}
    with workers:
        assert client.post('/api/sequence-run', json=request).status_code == 429
    assert (
        client.post('/api/sequence-run', json={**request, 'steps': [1]}).status_code
        == 422
    )
    response = client.post('/api/sequence-run', json=request)
    assert response.status_code == 200
    assert response.json()['status'] == 'succeeded'
    assert response.json()['stages'][1]['completed_steps'] == 2
    # Worker slot is released, including after request completion.
    assert workers.acquire(blocking=False)
    workers.release()
