"""Model-only schema and explicit user-defined combination contracts."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from osmg.app.schemas import (
    AnalyzeRequest,
    ModelInput,
    analyze_input_sha256,
    canonical_analyze_input_json,
)


@pytest.fixture
def definition() -> dict[str, Any]:
    """A solve-ready frame document without execution fields."""
    return {
        'name': 'Model',
        'dimensionality': '2D Frame',
        'units': 'kN, m',
        'nodes': [
            {'name': 'A', 'coordinates': [0, 0]},
            {'name': 'B', 'coordinates': [3, 0]},
        ],
        'sections': [{'name': 'S', 'e_mod': 200e6, 'area': 0.02, 'inertia': 8e-5}],
        'beams': [{'name': 'M', 'start': 'A', 'end': 'B', 'section': 'S'}],
        'supports': [{'node': 'A', 'dofs': [True, True, True]}],
        'cases': [
            {'name': 'D', 'loads': [{'node': 'B', 'values': [0, -10, 0]}]},
            {'name': 'L', 'loads': [{'node': 'B', 'values': [0, -2, 0]}]},
            {
                'name': 'W',
                'member_loads': [
                    {'member': 'M', 'coordinate_system': 'global', 'values': [3, 4]}
                ],
            },
        ],
    }


def test_model_only_and_run_wire_compatibility(definition: dict[str, Any]) -> None:
    model = ModelInput.model_validate(definition)
    assert model.combinations == []
    assert 'case_name' not in model.model_dump()
    assert 'steps' not in model.model_dump()
    with pytest.raises(ValidationError, match='Extra inputs are not permitted'):
        ModelInput.model_validate({**definition, 'case_name': 'D', 'steps': 1})

    request = AnalyzeRequest.model_validate({**definition, 'case_name': 'D'})
    assert request.steps == 1
    assert request.model_dump(exclude={'case_name', 'steps'}) == model.model_dump()
    with pytest.raises(ValidationError, match='Unknown static load case'):
        AnalyzeRequest.model_validate({**definition, 'case_name': 'UNKNOWN'})

    alternate = AnalyzeRequest.model_validate(
        {**definition, 'case_name': 'W', 'steps': 2}
    )
    assert alternate.model_dump(exclude={'case_name', 'steps'}) == model.model_dump()
    assert analyze_input_sha256(request) != analyze_input_sha256(alternate)


def test_run_specific_limits_are_not_model_revision_limits(
    definition: dict[str, Any],
) -> None:
    definition['nodes'].extend(
        {'name': f'Extra_{i}', 'coordinates': [0, i + 1]} for i in range(500)
    )
    model = ModelInput.model_validate(definition)
    assert len(model.nodes) == 502
    with pytest.raises(ValidationError, match='Number of nodes times steps exceeds'):
        AnalyzeRequest.model_validate({**definition, 'case_name': 'D', 'steps': 100})


def test_combination_definitions_preserved_but_not_executed(
    definition: dict[str, Any],
) -> None:
    definitions = [
        {'name': 'Project combo', 'factors': {'D': 1.2, 'L': -0.5, 'W': 0}},
        {'name': 'Wind reversed', 'factors': {'W': -1.0}},
    ]
    model = ModelInput.model_validate({**definition, 'combinations': definitions})
    assert model.combinations[0].factors == {'D': 1.2, 'L': -0.5, 'W': 0.0}
    request = AnalyzeRequest.model_validate(
        {**model.model_dump(mode='json'), 'case_name': 'D', 'steps': 3}
    )
    snapshot = json.loads(canonical_analyze_input_json(request))
    assert snapshot['combinations'] == model.model_dump(mode='json')['combinations']
    assert snapshot['case_name'] == 'D'
    original = AnalyzeRequest.model_validate(
        {**definition, 'case_name': 'D', 'steps': 3}
    )
    assert analyze_input_sha256(original) != analyze_input_sha256(request)


@pytest.mark.parametrize(
    'combinations',
    [
        [{'name': 'Empty', 'factors': {}}],
        [{'name': 'Zero', 'factors': {'D': 0, 'L': 0}}],
        [{'name': 'Unknown', 'factors': {'Unregistered': 1}}],
        [{'name': 'NaN', 'factors': {'D': float('nan')}}],
        [{'name': 'Infinity', 'factors': {'D': float('inf')}}],
        [{'name': 'String', 'factors': {'D': '1.2'}}],
        [{'name': 'Boolean', 'factors': {'D': True}}],
        [{'name': 'Clash', 'factors': {'D': 1, ' D ': 2}}],
        [
            {'name': 'Invalid', 'factors': {'D': 1}},
            {'name': 'Invalid', 'factors': {'L': 1}},
        ],
        [{'name': '.', 'factors': {'D': 1}}],
    ],
)
def test_invalid_combinations_rejected(
    definition: dict[str, Any], combinations: list[dict[str, Any]]
) -> None:
    invalid = {**definition, 'combinations': combinations}
    with pytest.raises(ValidationError):
        ModelInput.model_validate(invalid)
    with pytest.raises(ValidationError):
        AnalyzeRequest.model_validate({**invalid, 'case_name': 'D'})


def test_combination_count_bounded(definition: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ModelInput.model_validate(
            {
                **definition,
                'combinations': [
                    {'name': f'Combo_{i}', 'factors': {'D': 1}} for i in range(101)
                ],
            }
        )


def test_single_case_api_ignores_combination_definition(
    definition: dict[str, Any],
) -> None:
    # Named combination definitions alone never request execution. The
    # selected independent static case remains exactly as specified.
    pytest.importorskip('openseespy.opensees')
    module = pytest.importorskip('fastapi.testclient')
    api = pytest.importorskip('osmg.app.api')
    client = module.TestClient(api.create_app(), base_url='http://127.0.0.1:8765')
    response = client.post(
        '/api/analyze',
        json={
            **definition,
            'combinations': [{'name': 'Not selected', 'factors': {'D': 5, 'L': -2}}],
            'case_name': 'D',
            'steps': 2,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['case_name'] == 'D'
    assert result['steps'][-1]['reactions']['A'][1] == pytest.approx(10.0)
    assert result['steps'][-1]['member_forces']['M']['i']['Mz'] == pytest.approx(
        30.0
    )


def test_empty_and_partial_draft_definition() -> None:
    minimal = {
        'name': 'Empty draft',
        'dimensionality': '2D Frame',
        'units': 'kN, m',
    }
    model = ModelInput.model_validate(minimal)
    assert model.model_dump() == {
        **minimal,
        'nodes': [],
        'sections': [],
        'beams': [],
        'supports': [],
        'cases': [],
        'combinations': [],
        'load_patterns': [],
        'mass_sources': [],
        'modal_cases': [],
        'response_spectrum_cases': [],
        'sequence_cases': [],
        'reference_grids': [],
        'shell_sections': [],
        'shells': [],
        'solid_materials': [],
        'bricks': [],
    }
    with pytest.raises(ValidationError):
        AnalyzeRequest.model_validate({**model.model_dump(), 'case_name': 'D'})

    node_only = {
        **minimal,
        'nodes': [{'name': 'A', 'coordinates': [0, 0]}],
    }
    assert ModelInput.model_validate(node_only).nodes[0].name == 'A'
    with pytest.raises(ValidationError, match='Unknown support node'):
        ModelInput.model_validate(
            {**node_only, 'supports': [{'node': 'Unknown', 'dofs': [True] * 3}]}
        )
    with pytest.raises(ValidationError, match='Unknown beam end node'):
        ModelInput.model_validate(
            {
                **node_only,
                'sections': [
                    {'name': 'S', 'e_mod': 2e8, 'area': 0.01, 'inertia': 1e-5}
                ],
                'beams': [
                    {'name': 'M', 'start': 'A', 'end': 'Missing', 'section': 'S'}
                ],
            }
        )


def test_unrestrained_draft_is_valid_but_execution_rejected(
    definition: dict[str, Any],
) -> None:
    definition['supports'] = [{'node': 'A', 'dofs': [False, False, False]}]
    model = ModelInput.model_validate(definition)
    assert not any(model.supports[0].dofs)
    with pytest.raises(
        ValidationError, match='At least one degree of freedom must be restrained'
    ):
        AnalyzeRequest.model_validate({**definition, 'case_name': 'D'})


def test_reference_grids(definition: dict[str, Any]) -> None:
    """Datum edits are model-only, without node motion or structural constraints."""
    from osmg.app.model_document import model_sha256  # noqa: PLC0415
    from osmg.app.project_diff import semantic_diff  # noqa: PLC0415

    before = ModelInput.model_validate(definition)
    grids = [
        {
            'axis': 'Z',
            'lines': [
                {'name': 'Base', 'coordinate': 0},
                {'name': 'Roof', 'coordinate': 5.5},
            ],
        }
    ]
    after = ModelInput.model_validate({**definition, 'reference_grids': grids})
    assert before.nodes == after.nodes
    assert before.supports == after.supports
    a, b = model_sha256(before), model_sha256(after)
    assert a != b
    diff = semantic_diff(before.model_dump(), after.model_dump(), a, b)
    assert 'Z' in diff['collections']['reference_grids']['added']
    with pytest.raises(ValidationError):
        ModelInput.model_validate(
            {**definition, 'reference_grids': [*grids, *grids]}
        )
    with pytest.raises(ValidationError):
        ModelInput.model_validate(
            {**definition, 'reference_grids': [{**grids[0], 'axis': 'Y'}]}
        )
    with pytest.raises(ValidationError):
        ModelInput.model_validate(
            {
                **definition,
                'reference_grids': [
                    {**grids[0], 'lines': list(reversed(grids[0]['lines']))}
                ],
            }
        )
