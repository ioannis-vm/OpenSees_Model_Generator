"""Structured mesh creation, exact reuse and native patch tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from osmg.app.native_mesh import NativeMeshRequest, create_native_mesh

if TYPE_CHECKING:
    from pathlib import Path


def _request(kind: str) -> dict[str, Any]:
    shell = kind == 'shell'
    model = {
        'name': 'Mesh',
        'dimensionality': '3D Frame' if shell else '3D Solid',
        'units': 'consistent',
        'shell_sections': [
            {'name': 'P', 'e_mod': 2000, 'poisson': 0, 'thickness': 0.2}
        ]
        if shell
        else [],
        'solid_materials': []
        if shell
        else [{'name': 'P', 'e_mod': 2000, 'poisson': 0}],
    }
    mesh = {
        'kind': kind,
        'origin': [0, 0, 0],
        'spans': [1, 2] if shell else [1, 1, 2],
        'subdivisions': [2, 2] if shell else [2, 2, 2],
        'property_name': 'P',
        'prefix': 'Mesh',
    }
    if shell:
        mesh['plane'] = 'XZ'
    return {'model': model, 'mesh': mesh}


@pytest.mark.parametrize(
    ('kind', 'count_nodes', 'count_elements'), [('shell', 9, 4), ('brick', 27, 8)]
)
def test_mesh_patch(
    kind: str, count_nodes: int, count_elements: int, tmp_path: Path
) -> None:
    pytest.importorskip('openseespy.opensees')
    from osmg.app.schemas import AnalyzeRequest  # noqa: PLC0415
    from osmg.app.worker import solve  # noqa: PLC0415

    request = NativeMeshRequest.model_validate(_request(kind))
    result = create_native_mesh(request)
    original = request.model
    assert not original.nodes
    assert not original.shells
    assert not original.bricks
    assert not result.model.supports
    assert not result.model.cases
    assert len(result.created_nodes) == count_nodes
    assert len(result.created_elements) == count_elements
    assert len({tuple(n.coordinates) for n in result.model.nodes}) == count_nodes
    model = result.model.model_dump()
    shell = kind == 'shell'
    # Pure axial extension with linear displacement over the height; constrain
    # transverse translations (and plate rotations). Uniform nodal traction
    # weights at the mesh boundary preserve the constant axial stress patch.
    model['supports'] = [
        {
            'node': n['name'],
            'dofs': [True, True, n['coordinates'][2] == 0]
            + ([True] * 3 if shell else []),
        }
        for n in model['nodes']
    ]
    loads = []
    for n in model['nodes']:
        x, y, z = n['coordinates']
        if z != 2:
            continue
        xw = 0.5 if x == 0.5 else 0.25
        yw = 1 if shell else 0.5 if y == 0.5 else 0.25
        loads.append(
            {
                'node': n['name'],
                'values': [0, 0, xw * yw] + ([0] * 3 if shell else []),
            }
        )
    model['cases'] = [{'name': 'Axial', 'loads': loads}]
    response = solve(
        AnalyzeRequest.model_validate({**model, 'case_name': 'Axial', 'steps': 2}),
        tmp_path / 'native',
    )
    end = response.steps[-1]
    assert sum(r[2] for r in end.reactions.values()) == pytest.approx(-1, abs=1e-9)
    for n in model['nodes']:
        assert end.displacements[n['name']][2] == pytest.approx(
            n['coordinates'][2] / (2000 * (0.2 if shell else 1)), abs=1e-10
        )
    assert len(end.element_nodal_actions) == count_elements
    if shell:
        assert not end.brick_point_responses
        assert set(end.shell_point_responses) == set(result.created_elements)
        for points in end.shell_point_responses.values():
            assert [point.point for point in points] == [1, 2, 3, 4]
            for point in points:
                assert point.resultants == pytest.approx(
                    [0, 1, 0, 0, 0, 0, 0, 0], abs=1e-9
                )
                assert point.deformations == pytest.approx(
                    [0, 1 / 400, 0, 0, 0, 0, 0, 0], abs=1e-10
                )
    else:
        assert not end.shell_point_responses
        assert set(end.brick_point_responses) == set(result.created_elements)
        for points in end.brick_point_responses.values():
            assert [point.point for point in points] == list(range(1, 9))
            for point in points:
                assert point.stresses == pytest.approx([0, 0, 1, 0, 0, 0], abs=1e-9)
                assert point.strains == pytest.approx(
                    [0, 0, 1 / 2000, 0, 0, 0], abs=1e-10
                )
    assert all(
        sum(v[2] for v in action.values()) == pytest.approx(0, abs=1e-9)
        for action in end.element_nodal_actions.values()
    )


def test_native_mesh_reuse_and_failure() -> None:
    raw = _request('shell')
    raw['model']['nodes'] = [{'name': 'existing', 'coordinates': [0, 0, 0]}]
    with pytest.raises(ValueError, match='Coincident'):
        create_native_mesh(NativeMeshRequest.model_validate(raw))
    raw['mesh']['reuse_existing_nodes'] = True
    result = create_native_mesh(NativeMeshRequest.model_validate(raw))
    assert result.reused_nodes == ['existing']
    assert len(result.created_nodes) == 8
    assert result.model.shells[0].nodes[0] == 'existing'
    raw['model']['nodes'].append({'name': 'another', 'coordinates': [0, 0, 0]})
    with pytest.raises(ValueError, match='Coincident'):
        create_native_mesh(NativeMeshRequest.model_validate(raw))
    raw['model']['nodes'] = []
    raw['mesh']['subdivisions'] = [1000, 1000]
    with pytest.raises(ValueError, match='limit'):
        create_native_mesh(NativeMeshRequest.model_validate(raw))


def test_native_mesh_rest() -> None:
    from fastapi import FastAPI  # noqa: PLC0415
    from fastapi.testclient import TestClient  # noqa: PLC0415

    from osmg.app.native_mesh import register_native_mesh_routes  # noqa: PLC0415

    app = FastAPI()
    register_native_mesh_routes(app)
    raw = _request('brick')
    response = TestClient(app).post('/api/native-mesh', json=raw)
    assert response.status_code == 200, response.text
    assert response.json() == create_native_mesh(
        NativeMeshRequest.model_validate(raw)
    ).model_dump(mode='json')
    raw['mesh']['property_name'] = 'missing'
    assert TestClient(app).post('/api/native-mesh', json=raw).status_code == 422
