"""Reusable, explicit load patterns in canonical and native static workflows."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest
from pydantic import ValidationError

from osmg.app.model_document import model_sha256
from osmg.app.project_store import diff_documents
from osmg.app.schemas import ModelInput
from osmg.tests.test_app_cli import _document, _run, _success, _write

if TYPE_CHECKING:
    from pathlib import Path


def _patterns() -> dict[str, Any]:
    model = _document()['project']
    model['load_patterns'] = [
        {
            'name': 'D',
            'loads': [
                {'node': 'N2', 'values': [0.0, -2000.0, 0.0]},
                {'node': 'N2', 'values': [0.0, -3000.0, 0.0]},
            ],
            'member_loads': [
                {
                    'member': 'B1',
                    'coordinate_system': 'global',
                    'values': [0.0, -1000.0],
                },
            ],
        },
        {
            'name': 'W',
            'loads': [{'node': 'N2', 'values': [20000.0, 0.0, 0.0]}],
            'member_loads': [
                {
                    'member': 'B1',
                    'coordinate_system': 'global',
                    'values': [400.0, 0.0],
                },
                {
                    'member': 'B1',
                    'coordinate_system': 'global',
                    'values': [600.0, 0.0],
                },
            ],
        },
    ]
    model['cases'] = [
        {'name': 'Gravity', 'pattern_factors': {'D': 1.0}},
        {'name': 'Wind', 'pattern_factors': {'W': 1.0}},
        {'name': 'Concurrent', 'pattern_factors': {'D': 1.2, 'W': 0.5}},
        {'name': 'Zero', 'pattern_factors': {'D': 0.0, 'W': 0.0}},
        {'name': 'WindReverse', 'pattern_factors': {'W': -1.0}},
    ]
    return model


def test_pattern_resolution_and_model_diff() -> None:
    """Reusable loads are unchanged, named factors and assignments are diffable."""
    model = _patterns()
    parsed = ModelInput.model_validate(model)
    resolved = parsed.resolved_case_loads(parsed.cases[2])
    assert resolved == ({'N2': [10000.0, -6000.0, 0.0]}, {'B1': [500.0, -1200.0]})
    assert parsed.resolved_case_loads(parsed.cases[3]) == (
        {'N2': [0.0, 0.0, 0.0]},
        {'B1': [0.0, 0.0]},
    )
    assert parsed.resolved_case_loads(parsed.cases[4])[0]['N2'][0] == -20000.0
    reordered = deepcopy(model)
    reordered['cases'][2]['pattern_factors'] = {'W': 0.5, 'D': 1.2}
    assert model_sha256(model) == model_sha256(reordered)
    assert (
        ModelInput.model_validate(reordered).resolved_case_loads(parsed.cases[2])
        == resolved
    )
    after = deepcopy(model)
    after['load_patterns'][0]['loads'][1]['values'][1] = -4000.0
    after['cases'][2]['pattern_factors']['D'] = 1.3
    diff = diff_documents(model, after)
    assert diff['collections']['load_patterns']['changed']['D']['loads']['changed'][
        'N2'
    ]
    assert diff['collections']['cases']['changed']['Concurrent']['pattern_factors']
    assert model_sha256(model) != model_sha256(after)


@pytest.mark.parametrize(
    ('kind', 'message'),
    [
        ('unknown', 'Unknown load pattern'),
        ('duplicate', 'Load pattern names must be unique'),
        ('mixed', 'cannot mix inline loads'),
        ('collision', 'unique after normalization'),
        ('missing_node', 'Unknown loaded node'),
        ('missing_member', 'Unknown loaded member'),
        ('wrong_dofs', 'requires 3 entries'),
        ('wrong_udl', 'requires 2 entries'),
        ('nonfinite', 'finite number'),
        ('overflow', 'Nonfinite effective load'),
        ('sum_overflow', 'Nonfinite effective load'),
    ],
)
def test_invalid_pattern_definitions(kind: str, message: str) -> None:  # noqa: C901
    """Reject missing targets, ambiguous loads and nonfinite effective scaling."""
    model = _patterns()
    if kind == 'unknown':
        model['cases'][0]['pattern_factors'] = {'missing': 1.0}
    elif kind == 'duplicate':
        model['load_patterns'].append(deepcopy(model['load_patterns'][0]))
    elif kind == 'mixed':
        model['cases'][0]['loads'] = [{'node': 'N2', 'values': [0.0, 1.0, 0.0]}]
    elif kind == 'collision':
        model['cases'][0]['pattern_factors'] = {'D': 1.0, ' D ': 2.0}
    elif kind == 'missing_node':
        model['load_patterns'][0]['loads'][0]['node'] = 'missing'
    elif kind == 'missing_member':
        model['load_patterns'][0]['member_loads'][0]['member'] = 'missing'
    elif kind == 'wrong_dofs':
        model['load_patterns'][0]['loads'][0]['values'] = [1.0, 2.0, 3.0, 4.0]
    elif kind == 'wrong_udl':
        model['load_patterns'][0]['member_loads'][0]['values'] = [1.0, 2.0, 3.0]
    elif kind == 'nonfinite':
        model['cases'][0]['pattern_factors']['D'] = float('inf')
    elif kind == 'overflow':
        model['cases'][0]['pattern_factors']['D'] = 1e308
    elif kind == 'sum_overflow':
        model['load_patterns'][0]['loads'][0]['values'][1] = 1e308
        model['load_patterns'][0]['loads'][1]['values'][1] = 1e308
    with pytest.raises(ValidationError, match=message):
        ModelInput.model_validate(model)


def test_native_signed_simultaneous_pattern_cases(tmp_path: Path) -> None:
    """Actual CLI solves gravity, wind and simultaneous factored patterns."""
    source = _write(tmp_path / 'patterns.json', _patterns())
    e_mod, area, inertia, length = 2e11, 0.02, 0.00004, 3.0
    dx = 20000 * length**3 / (3 * e_mod * inertia) + 1000 * length**4 / (
        8 * e_mod * inertia
    )
    dy = -(5000 * length + 1000 * length**2 / 2) / (e_mod * area)
    expected = {
        'Gravity': (0.0, dy, 0.0, 8000.0),
        'Wind': (dx, 0.0, -23000.0, 0.0),
        'Concurrent': (0.5 * dx, 1.2 * dy, -11500.0, 9600.0),
        'Zero': (0.0, 0.0, 0.0, 0.0),
        'WindReverse': (-dx, 0.0, 23000.0, 0.0),
    }
    for name, (ux, uy, rx, ry) in expected.items():
        result = _success(_run('solve', source, '--case', name, '--steps', 2))
        final = result['steps'][-1]
        assert final['displacements']['N2'][:2] == pytest.approx([ux, uy], abs=1e-11)
        assert final['reactions']['N1'][:2] == pytest.approx([rx, ry], abs=1e-7)
        assert result['provenance']['final_load_factor'] == 1.0


def test_empty_draft_and_legacy_inline_remain_valid() -> None:
    """Patterns are optional and existing legacy loads retain additive semantics."""
    model = ModelInput.model_validate(_document()['project'])
    assert not model.load_patterns
    assert not model.cases[0].pattern_factors
    assert model.resolved_case_loads(model.cases[0])[0] == {
        'N2': [20000.0, 0.0, 0.0]
    }
    draft = ModelInput(name='Draft', dimensionality='2D Frame', units='N-m')
    assert draft.load_patterns == []
