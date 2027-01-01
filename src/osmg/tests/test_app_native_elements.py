"""Actual OpenSees shell and solid patch tests through Studio interfaces."""

from __future__ import annotations

import json
import subprocess  # noqa: S404
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import pytest


def _patch(kind: str) -> dict[str, Any]:
    shell = kind == 'shell'
    coordinates = (
        [(0, 0, 0), (1, 0, 0), (1, 0, 2), (0, 0, 2)]
        if shell
        else [(x, y, z) for z in (0, 2) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    )
    nodes = [
        {'name': f'N{i}', 'coordinates': list(point)}
        for i, point in enumerate(coordinates)
    ]
    loaded = [node['name'] for node in nodes if node['coordinates'][2] != 0]
    supports = [
        {
            'node': node['name'],
            'dofs': [True, True, node['name'] not in loaded]
            + ([True] * 3 if shell else []),
        }
        for node in nodes
    ]
    data = {
        'name': kind,
        'dimensionality': '3D Frame' if shell else '3D Solid',
        'units': 'consistent',
        'nodes': nodes,
        'supports': supports,
        'cases': [
            {
                'name': 'Axial',
                'loads': [
                    {
                        'node': name,
                        'values': [0, 0, 1 / len(loaded)]
                        + ([0] * 3 if shell else []),
                    }
                    for name in loaded
                ],
            }
        ],
        'case_name': 'Axial',
        'steps': 2,
    }
    if shell:
        data.update(
            shell_sections=[
                {'name': 'S', 'e_mod': 2000, 'poisson': 0, 'thickness': 0.2}
            ],
            shells=[
                {
                    'name': 'Panel',
                    'nodes': [n['name'] for n in nodes],
                    'section': 'S',
                }
            ],
        )
    else:
        data.update(
            solid_materials=[{'name': 'M', 'e_mod': 2000, 'poisson': 0}],
            bricks=[
                {
                    'name': 'Panel',
                    'nodes': [n['name'] for n in nodes],
                    'material': 'M',
                }
            ],
        )
    return data


def _check(data: dict[str, Any], result: dict[str, Any]) -> None:
    shell = data['dimensionality'] == '3D Frame'
    assert result['model']['elements'][0]['type'] == (
        'ShellMITC4' if shell else 'stdBrick'
    )
    assert result['model']['elements'][0]['nodes'] == [
        n['name'] for n in data['nodes']
    ]
    assert len(result['steps']) == 2
    for i, step in enumerate(result['steps'], 1):
        assert not step['member_forces']
        if shell:
            assert not step['brick_point_responses']
            points = step['shell_point_responses']['Panel']
            assert [point['point'] for point in points] == [1, 2, 3, 4]
            for point in points:
                assert point['resultants'] == pytest.approx(
                    [0, i / 2, 0, 0, 0, 0, 0, 0], abs=1e-9
                )
                assert point['deformations'] == pytest.approx(
                    [0, i / 2 / 400, 0, 0, 0, 0, 0, 0], abs=1e-10
                )
        else:
            assert not step['shell_point_responses']
            points = step['brick_point_responses']['Panel']
            assert [point['point'] for point in points] == list(range(1, 9))
            for point in points:
                assert point['stresses'] == pytest.approx(
                    [0, 0, i / 2, 0, 0, 0], abs=1e-9
                )
                assert point['strains'] == pytest.approx(
                    [0, 0, i / 2 / 2000, 0, 0, 0], abs=1e-10
                )
        actions = step['element_nodal_actions']['Panel']
        assert set(actions) == {node['name'] for node in data['nodes']}
        for node in data['nodes']:
            name, coords = node['name'], node['coordinates']
            loaded = coords[2] != 0
            expected = i / 2 * 2 / (2000 * (0.2 if shell else 1))
            assert step['displacements'][name][2] == pytest.approx(
                expected if loaded else 0
            )
            expected_force = i / 2 / (2 if shell else 4)
            assert len(actions[name]) == (6 if shell else 3)
            assert actions[name][2] == pytest.approx(
                expected_force if loaded else -expected_force
            )
            assert step['reactions'][name][2] == pytest.approx(
                0 if loaded else -expected_force, abs=1e-10
            )
        assert sum(v[2] for v in actions.values()) == pytest.approx(0, abs=1e-10)
    assert result['provenance']['completed_steps'] == 2
    assert (
        result['provenance']['analysis_settings']['record_element_point_responses']
        is True
    )


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_native_element_api(kind: str) -> None:
    pytest.importorskip('openseespy.opensees')
    api = pytest.importorskip('osmg.app.api')
    testclient = pytest.importorskip('fastapi.testclient')
    client = testclient.TestClient(
        api.create_app(), base_url='http://localhost:8765'
    )
    data = _patch(kind)
    response = client.post('/api/analyze', json=data)
    assert response.status_code == 200, response.text
    _check(data, response.json())


def test_native_mixed_frame_shell() -> None:
    pytest.importorskip('openseespy.opensees')
    api = pytest.importorskip('osmg.app.api')
    testclient = pytest.importorskip('fastapi.testclient')
    data = _patch('shell')
    data['nodes'] += [
        {'name': 'B', 'coordinates': [3, 0, 0]},
        {'name': 'T', 'coordinates': [3, 0, 2]},
    ]
    data['supports'] += [{'node': 'B', 'dofs': [True] * 6}]
    data['sections'] = [
        {
            'name': 'B',
            'e_mod': 2000,
            'area': 0.1,
            'inertia': 0.01,
            'i_y': 0.01,
            'g_mod': 1000,
            'j_mod': 0.02,
        }
    ]
    data['beams'] = [{'name': 'Beam', 'start': 'B', 'end': 'T', 'section': 'B'}]
    data['cases'][0]['loads'].append({'node': 'T', 'values': [0, 0, 1, 0, 0, 0]})
    response = testclient.TestClient(
        api.create_app(), base_url='http://localhost:8765'
    ).post('/api/analyze', json=data)
    assert response.status_code == 200, response.text
    step = response.json()['steps'][-1]
    assert set(step['member_forces']) == {'Beam'}
    assert set(step['element_nodal_actions']) == {'Panel'}
    assert set(step['shell_point_responses']) == {'Panel'}
    assert step['shell_point_responses']['Panel'][0]['resultants'][
        1
    ] == pytest.approx(1)
    assert step['displacements']['T'][2] == pytest.approx(0.01)
    assert step['reactions']['B'][2] == pytest.approx(-1)


def test_native_brick_cli() -> None:
    pytest.importorskip('openseespy.opensees')
    data = _patch('brick')
    result = subprocess.run(  # noqa: S603
        [sys.executable, '-m', 'osmg.app.cli', 'solve', '-'],
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    _check(data, json.loads(result.stdout))


@pytest.mark.parametrize(
    'contents',
    ['1 3 4\n', '0.5 1 2\n1 nan 4\n', '0.5 1\n1 2\n', '0.25 1 2\n1 3 4\n'],
)
def test_incomplete_native_action_record_is_rejected(
    tmp_path: Path, contents: str
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.analysis.recorders import ElementRecorder  # noqa: PLC0415
    from osmg.analysis.workflow import _validate_native_data  # noqa: PLC0415
    from osmg.core.model import Model  # noqa: PLC0415

    path = tmp_path / 'invalid_actions.txt'
    path.write_text(contents, encoding='utf-8')
    recorder = ElementRecorder(
        uid_generator=Model('Record validation', '3D Frame').uid_generator,
        file_name=str(path),
        recorder_type='Element',
        elements=(1,),
        element_arguments=('forces',),
        number_of_significant_digits=12,
        output_time=True,
        response_components={1: ('a', 'b')},
    )
    with pytest.raises((ValueError, RuntimeError)):
        _validate_native_data(recorder, 2)
