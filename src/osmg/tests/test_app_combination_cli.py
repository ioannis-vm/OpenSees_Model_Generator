"""Native subprocess regression for model-defined signed combinations."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from osmg.tests.test_app_cli import _document, _error, _run, _success, _write

if TYPE_CHECKING:
    from pathlib import Path


def _combined_document() -> dict[str, Any]:
    document = _document()
    document['project']['combinations'] = [
        {'name': 'A', 'factors': {'WIND': 1.2, 'GRAVITY': -0.5}},
        {'name': 'B', 'factors': {'WIND': -0.8, 'GRAVITY': 2.0}},
    ]
    return document


def test_signed_native_combinations(tmp_path: Path) -> None:
    """Both independent cases solve, with native displacements/reactions/end actions."""
    document = _combined_document()
    source = _write(tmp_path / 'project.json', document)
    output = tmp_path / 'result.json'
    result = _success(
        _run(
            'combine',
            source,
            '--assume-linear-elastic',
            '--steps',
            2,
            '--output',
            output,
        )
    )
    assert result['combinations'] == ['A', 'B']
    assert len(result['execution_sha256']) == 64
    assert len(result['model_sha256']) == 64
    data = json.loads(output.read_text(encoding='utf-8'))
    assert set(data['source_cases']) == {'WIND', 'GRAVITY'}
    assert data['model_sha256'] == result['model_sha256']
    assert data['execution_sha256'] == result['execution_sha256']
    demand = {
        (row['combination'], row['response'], row['name'], row['component']): row[
            'value'
        ]
        for row in data['values']
    }
    assert demand['A', 'displacement', 'N2', '1'] == pytest.approx(1.2 * 0.0225)
    assert demand['B', 'displacement', 'N2', '1'] == pytest.approx(-0.8 * 0.0225)
    assert demand['A', 'displacement', 'N2', '2'] == pytest.approx(
        0.5 * 5000 * 3 / (2e11 * 0.02)
    )
    assert demand['B', 'reaction', 'N1', '1'] == pytest.approx(16000)
    assert demand['B', 'reaction', 'N1', '2'] == pytest.approx(10000)
    assert abs(
        demand['A', 'local_member_end_action', 'B1', 'i:Mz']
    ) == pytest.approx(72000)
    assert demand['B', 'local_member_end_action', 'B1', 'i:Mz'] / demand[
        'A', 'local_member_end_action', 'B1', 'i:Mz'
    ] == pytest.approx(-0.8 / 1.2)
    envelope = next(
        row
        for row in data['envelope']
        if (row['response'], row['name'], row['component'])
        == ('displacement', 'N2', '1')
    )
    assert envelope['min_combination'] == 'B'
    assert envelope['max_combination'] == 'A'
    assert envelope['min'] == pytest.approx(-0.018)
    assert envelope['max'] == pytest.approx(0.027)
    assert json.loads(source.read_text(encoding='utf-8')) == document
    assert all(
        p['completed_steps'] == 2 and p['final_load_factor'] == 1
        for p in data['source_cases'].values()
    )
    _error(
        _run('combine', source, '--assume-linear-elastic', '--output', output),
        3,
        'output_exists',
    )
    _error(
        _run(
            'combine',
            source,
            '--assume-linear-elastic',
            '--output',
            source,
            '--overwrite',
        ),
        3,
        'output_is_input',
    )


def test_selection_and_invalid_inputs(tmp_path: Path) -> None:
    """Combinations are explicit choices, not positional or implicit factors."""
    document = _combined_document()
    source = _write(tmp_path / 'project.json', document)
    _error(_run('combine', source), 2, 'linear_assumption_required')
    _error(
        _run(
            'combine', source, '--assume-linear-elastic', '--combination', 'missing'
        ),
        2,
        'invalid_combinations',
    )
    # Saved GUI run controls may be stale; the command consumes model only.
    document['analysis'] = {'caseName': 'stale', 'steps': 0}
    _write(source, document)
    result = _success(
        _run('combine', source, '--assume-linear-elastic', '--combination', 'B')
    )
    assert set(result['factors']) == {'B'}
    assert len(result['model_sha256']) == 64
    assert len(result['execution_sha256']) == 64
    assert all(
        row['min_combination'] == row['max_combination'] == 'B'
        for row in result['envelope']
    )
    document['project']['combinations'][0]['factors']['unknown'] = 1.0
    _write(source, document)
    _error(_run('combine', source, '--assume-linear-elastic'), 2, 'invalid_project')


def test_failed_native_case_never_publishes(tmp_path: Path) -> None:
    """A genuinely unstable frame cannot yield successful factored demands."""
    document = _combined_document()
    document['project']['supports'][0]['dofs'] = [False, True, False]
    source = _write(tmp_path / 'unstable.json', document)
    output = tmp_path / 'result.json'
    _error(
        _run('combine', source, '--assume-linear-elastic', '--output', output),
        4,
        'solve_failed',
    )
    assert not output.exists()
