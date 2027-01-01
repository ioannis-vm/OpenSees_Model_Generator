"""Validate model-only native shells and solids and reject incompatible DOFs."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from osmg.app.model_document import model_sha256
from osmg.app.project_diff import semantic_diff
from osmg.app.schemas import AnalyzeRequest, ModelInput, ResultStep, model_dimensions


def _definition(kind: str) -> dict:
    solid = kind == 'brick'
    coordinates = [
        [0, 0, 0],
        [2, 0, 0],
        [2, 1, 0],
        [0, 1, 0],
    ]
    if solid:
        coordinates += [[x, y, 3] for x, y, _ in coordinates]
    ndf = 3 if solid else 6
    names = [f'N{i}' for i in range(len(coordinates))]
    data = {
        'name': 'Patch',
        'units': 'N-m',
        'dimensionality': '3D Solid' if solid else '3D Frame',
        'nodes': [
            {'name': name, 'coordinates': point}
            for name, point in zip(names, coordinates, strict=True)
        ],
        'supports': [{'node': names[0], 'dofs': [True] * ndf}],
        'cases': [
            {'name': 'TEST', 'loads': [{'node': names[-1], 'values': [1.0] * ndf}]}
        ],
    }
    if solid:
        data['solid_materials'] = [
            {'name': 'Elastic', 'e_mod': 2000, 'poisson': 0.25}
        ]
        data['bricks'] = [{'name': 'E1', 'nodes': names, 'material': 'Elastic'}]
    else:
        data['shell_sections'] = [
            {'name': 'Elastic', 'e_mod': 2000, 'poisson': 0.25, 'thickness': 0.2}
        ]
        data['shells'] = [{'name': 'E1', 'nodes': names, 'section': 'Elastic'}]
    return data


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_element_model_and_run(kind: str) -> None:
    solid = kind == 'brick'
    data = _definition(kind)
    model = ModelInput.model_validate(data)
    assert model_dimensions(model.dimensionality) == (3, 3 if solid else 6)
    run = AnalyzeRequest.model_validate({**data, 'case_name': 'TEST'})
    assert not run.beams
    assert not run.sections
    assert model_sha256(model) == model_sha256(run)
    result = ResultStep(
        label='1',
        displacements={},
        reactions={},
        element_nodal_actions={
            'E1': {node.name: [0.0] * (3 if solid else 6) for node in model.nodes}
        },
    )
    assert len(result.element_nodal_actions['E1']) == len(model.nodes)
    changed = deepcopy(data)
    field = 'solid_materials' if solid else 'shell_sections'
    changed[field][0]['poisson'] = 0.0
    after = ModelInput.model_validate(changed)
    fingerprint = model_sha256(after)
    diff = semantic_diff(
        model.model_dump(), after.model_dump(), model_sha256(model), fingerprint
    )
    assert diff['collections'][field]['changed']
    draft = deepcopy(data)
    del draft['bricks' if solid else 'shells']
    ModelInput.model_validate(draft)
    with pytest.raises(ValidationError, match='At least one supported element'):
        AnalyzeRequest.model_validate({**draft, 'case_name': 'TEST'})


@pytest.mark.parametrize('kind', ['shell', 'brick'])
def test_reject_invalid_native_element(kind: str) -> None:
    solid = kind == 'brick'
    field = 'bricks' if solid else 'shells'
    properties = 'solid_materials' if solid else 'shell_sections'
    reference = 'material' if solid else 'section'
    for violation in (
        'order',
        'missing_node',
        'repeat_node',
        'duplicate',
        'property',
        'poisson',
        'domain',
        'dof',
    ):
        data = _definition(kind)
        element = data[field][0]
        if violation == 'order':
            element['nodes'][1], element['nodes'][2] = (
                element['nodes'][2],
                element['nodes'][1],
            )
        elif violation == 'missing_node':
            element['nodes'][0] = 'missing'
        elif violation == 'repeat_node':
            element['nodes'][1] = element['nodes'][0]
        elif violation == 'duplicate':
            data[field].append({**element, 'name': 'E2'})
        elif violation == 'property':
            element[reference] = 'missing'
        elif violation == 'poisson':
            data[properties][0]['poisson'] = 0.5
        elif violation == 'domain':
            data['dimensionality'] = '3D Frame' if solid else '3D Solid'
        else:
            data['supports'][0]['dofs'] = [True] * (6 if solid else 3)
        with pytest.raises(ValidationError):
            ModelInput.model_validate(data)


def test_shell_beam_mixed_and_nonplanar() -> None:
    data = _definition('shell')
    data['sections'] = [
        {
            'name': 'S',
            'e_mod': 2000,
            'area': 0.1,
            'inertia': 0.01,
            'i_y': 0.01,
            'g_mod': 800,
            'j_mod': 0.01,
        }
    ]
    data['beams'] = [{'name': 'B', 'start': 'N0', 'end': 'N1', 'section': 'S'}]
    AnalyzeRequest.model_validate({**data, 'case_name': 'TEST'})
    data['beams'][0]['name'] = 'E1'
    with pytest.raises(ValidationError, match='Element names'):
        ModelInput.model_validate(data)
    data['beams'][0]['name'] = 'B'
    data['nodes'][-1]['coordinates'][-1] = 0.2
    with pytest.raises(ValidationError, match='planar convex'):
        ModelInput.model_validate(data)
